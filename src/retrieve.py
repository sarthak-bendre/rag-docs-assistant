"""Step 3 - Retrieve: vector search, BM25, hybrid fusion (RRF) and optional cross-encoder rerank.

Two kinds of index share the same search code:
  * the persistent library index (Chroma + BM25 over data/index/), and
  * a small in-memory ``MemoryIndex`` for PDFs a user uploads in the app. It lives only in that
    user's session, so uploads are never written to disk or shown to other users.
"""
import json
import re
from dataclasses import dataclass
from functools import cached_property

import chromadb
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

from .config import settings

# Keep part numbers / specs like "6205-2RS", "M8x1.25", "3.5" as single tokens
TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-./][a-z0-9]+)*")

SCOPES = ("all", "library", "uploads")


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


@dataclass
class Hit:
    id: str
    text: str
    source: str
    page_start: int
    page_end: int
    score: float = 0.0
    uploaded: bool = False

    @property
    def page_label(self) -> str:
        if self.page_start == self.page_end:
            return f"p. {self.page_start}"
        return f"pp. {self.page_start}-{self.page_end}"


def _top_bm25(bm25: BM25Okapi, chunks: list[dict], query: str, n: int) -> list[tuple[dict, float]]:
    scores = bm25.get_scores(tokenize(query))
    top = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)[:n]
    return [(chunks[i], float(scores[i])) for i in top if scores[i] > 0]


class MemoryIndex:
    """In-memory vector + BM25 index for uploaded PDFs (one per user session)."""

    ID_PREFIX = "u-"

    def __init__(self):
        self.chunks: list[dict] = []
        self.vecs: np.ndarray | None = None
        self.bm25: BM25Okapi | None = None

    def __len__(self) -> int:
        return len(self.chunks)

    @property
    def sources(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for c in self.chunks:
            out[c["source"]] = out.get(c["source"], 0) + 1
        return out

    def add(self, chunks: list[dict], embedder: SentenceTransformer) -> None:
        if not chunks:
            return
        vecs = embedder.encode([c["text"] for c in chunks], normalize_embeddings=True, batch_size=16)
        self.chunks += chunks
        self.vecs = vecs if self.vecs is None else np.vstack([self.vecs, vecs])
        self._rebuild()

    def remove(self, source: str) -> None:
        keep = [i for i, c in enumerate(self.chunks) if c["source"] != source]
        self.chunks = [self.chunks[i] for i in keep]
        self.vecs = self.vecs[keep] if keep and self.vecs is not None else None
        self._rebuild()

    def _rebuild(self) -> None:
        self.bm25 = BM25Okapi([tokenize(c["text"]) for c in self.chunks]) if self.chunks else None

    @staticmethod
    def _hit(c: dict, score: float) -> Hit:
        return Hit(c["id"], c["text"], c["source"], c["page_start"], c["page_end"], score, uploaded=True)

    def vector_search(self, qvec: np.ndarray, n: int) -> list[Hit]:
        if not self.chunks:
            return []
        sims = self.vecs @ qvec
        top = np.argsort(-sims)[:n]
        return [self._hit(self.chunks[i], float(sims[i])) for i in top]

    def bm25_search(self, query: str, n: int) -> list[Hit]:
        if not self.chunks:
            return []
        return [self._hit(c, s) for c, s in _top_bm25(self.bm25, self.chunks, query, n)]


class Retriever:
    """mode: 'vector' | 'bm25' | 'hybrid'.  rerank: apply cross-encoder to the fused candidates."""

    def __init__(self, candidates: int = 20):
        self.candidates = candidates
        with open(settings.chunks_path, encoding="utf-8") as f:
            self.chunks = [json.loads(line) for line in f]
        self.by_id = {c["id"]: c for c in self.chunks}
        self.bm25 = BM25Okapi([tokenize(c["text"]) for c in self.chunks])
        client = chromadb.PersistentClient(path=str(settings.chroma_dir))
        self.col = client.get_collection(settings.collection)

    @cached_property
    def embedder(self) -> SentenceTransformer:
        return SentenceTransformer(settings.embed_model, device=settings.query_device)

    @cached_property
    def reranker(self) -> CrossEncoder:
        return CrossEncoder(settings.rerank_model, device=settings.query_device)

    def _hit(self, cid: str, score: float) -> Hit:
        c = self.by_id[cid]
        return Hit(cid, c["text"], c["source"], c["page_start"], c["page_end"], float(score))

    def embed_query(self, query: str) -> np.ndarray:
        return self.embedder.encode(settings.query_prefix + query, normalize_embeddings=True)

    def vector_search(self, query: str, n: int, qvec: np.ndarray | None = None) -> list[Hit]:
        q = self.embed_query(query) if qvec is None else qvec
        res = self.col.query(query_embeddings=[q.tolist()], n_results=n)
        return [self._hit(cid, 1 - d) for cid, d in zip(res["ids"][0], res["distances"][0])]

    def bm25_search(self, query: str, n: int) -> list[Hit]:
        return [self._hit(c["id"], s) for c, s in _top_bm25(self.bm25, self.chunks, query, n)]

    @staticmethod
    def rrf(*ranked_lists: list[Hit], k: int = 60) -> list[Hit]:
        """Reciprocal Rank Fusion: robust to the very different score scales of BM25 and cosine."""
        fused: dict[str, Hit] = {}
        for hits in ranked_lists:
            for rank, h in enumerate(hits):
                if h.id not in fused:
                    fused[h.id] = Hit(**{**h.__dict__, "score": 0.0})
                fused[h.id].score += 1.0 / (k + rank + 1)
        return sorted(fused.values(), key=lambda h: h.score, reverse=True)

    def rerank(self, query: str, hits: list[Hit]) -> list[Hit]:
        if not hits:
            return hits
        scores = self.reranker.predict([(query, h.text) for h in hits])
        for h, s in zip(hits, scores):
            h.score = float(s)
        return sorted(hits, key=lambda h: h.score, reverse=True)

    def _ranked_lists(self, query: str, mode: str, n: int, use_library: bool,
                      uploads: MemoryIndex | None) -> list[list[Hit]]:
        if mode not in ("vector", "bm25", "hybrid"):
            raise ValueError(f"unknown mode {mode!r}")
        lists: list[list[Hit]] = []
        qvec = self.embed_query(query) if mode != "bm25" else None
        if use_library:
            if mode != "bm25":
                lists.append(self.vector_search(query, n, qvec))
            if mode != "vector":
                lists.append(self.bm25_search(query, n))
        if uploads is not None and len(uploads):
            if mode != "bm25":
                lists.append(uploads.vector_search(qvec, n))
            if mode != "vector":
                lists.append(uploads.bm25_search(query, n))
        return [l for l in lists if l]

    def search(self, query: str, k: int = 5, mode: str = "hybrid", rerank: bool = True,
               extra_queries: list[str] | None = None, uploads: MemoryIndex | None = None,
               scope: str = "all") -> list[Hit]:
        """Retrieve the top-k passages for ``query``.

        extra_queries: alternative phrasings (multi-query expansion); every phrasing is searched and
            all ranked lists are fused with RRF. The reranker always scores against ``query``.
        uploads / scope: also search the session's uploaded PDFs ('all'), only them ('uploads'),
            or only the library ('library').
        """
        if scope not in SCOPES:
            raise ValueError(f"unknown scope {scope!r}")
        n = self.candidates
        queries = [query] + [q for q in dict.fromkeys(extra_queries or []) if q and q != query]
        lists = [lst for q in queries
                 for lst in self._ranked_lists(q, mode, n, scope != "uploads",
                                               uploads if scope != "library" else None)]
        if not lists:
            return []
        if len(lists) == 1:
            hits = lists[0][:n]
        else:
            # more phrasings / indexes -> a slightly bigger pool for the reranker to choose from
            hits = self.rrf(*lists)[: n if len(lists) <= 2 else int(n * 1.5)]
        if rerank:
            hits = self.rerank(query, hits)
        return hits[:k]
