"""Step 4 - Generate: grounded answer with numbered citations, or an explicit 'not found'.

Optional conversational layer:
  * condense - a follow-up like "what about for fans?" is rewritten into a standalone question
    using the recent chat history, so retrieval sees a complete query;
  * expand   - the LLM also writes a few alternative phrasings (manual-style terminology);
    each is searched and the ranked lists are fused with RRF (multi-query retrieval).
Both are done in a single small LLM call, and skipped entirely when neither is needed.
"""
import json
import logging
import re
from dataclasses import dataclass, field

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate

from .retrieve import Hit, MemoryIndex, Retriever

log = logging.getLogger(__name__)

NOT_FOUND = "Not found in the documents."

SYSTEM = f"""You are a technical assistant for maintenance engineers.
Answer the question using ONLY the numbered context passages below. Rules:
- Every factual statement must cite its passage(s) like [1] or [2][3].
- Quote numbers, units, limits and part numbers exactly as written in the passage.
- Do not use outside knowledge. Do not guess.
- Only state what the passages explicitly say. Never infer an answer from loosely related text
  (e.g. do not turn a passage about grounding into an answer about PPE).
- If the passages answer only part of the question, give that part and say what is not covered.
- If the passages do not contain the answer, reply exactly: "{NOT_FOUND}"
- Be concise: a direct answer first, then any essential conditions or warnings."""

HUMAN = """Context passages:
{context}

Question: {question}"""

PROMPT = ChatPromptTemplate.from_messages([("system", SYSTEM), ("human", HUMAN)])

REWRITE_SYSTEM = """You prepare search queries for a search engine over technical maintenance manuals.
You get the recent conversation and the user's latest message.
1. "standalone": rewrite the latest message as a complete question that makes sense without the
   conversation (resolve words like "it", "that", "what about ..."). If it is already complete
   on its own, copy it EXACTLY, character for character. Never answer it.
2. "queries": {n} short alternative search queries for the same information need, using the terms a
   technical manual would use (synonyms, formal names, related component names). Keep part numbers,
   model numbers and values exactly as written. Never add facts, numbers, intervals or values that
   are not already in the conversation or the message - you do not know the answer.
Reply with JSON only, no other text: {{"standalone": "...", "queries": ["...", "..."]}}"""

REWRITE_HUMAN = """Conversation so far:
{history}

Latest message: {question}"""

REWRITE_PROMPT = ChatPromptTemplate.from_messages([("system", REWRITE_SYSTEM), ("human", REWRITE_HUMAN)])


@dataclass
class Answer:
    question: str
    text: str
    hits: list[Hit]
    standalone: str = ""  # the question actually searched/answered (after rewriting)
    queries: list[str] = field(default_factory=list)  # extra phrasings used for retrieval

    @property
    def not_found(self) -> bool:
        return NOT_FOUND.lower().rstrip(".") in self.text.lower()

    @property
    def rewritten(self) -> bool:
        return bool(self.standalone) and self.standalone.strip() != self.question.strip()


def format_context(hits: list[Hit]) -> str:
    return "\n\n".join(
        f"[{i}] (source: {h.source}, {h.page_label})\n{h.text}" for i, h in enumerate(hits, 1)
    )


def normalize_citations(text: str) -> str:
    """Different models cite differently: map 【3】, [1, 2] and [1-3] to the canonical [1][2][3]."""
    text = re.sub(r"【\s*(\d{1,2})\s*(?:†[^】]*)?】", r"[\1]", text)

    def expand(m: re.Match) -> str:
        nums: list[int] = []
        for part in re.split(r"\s*,\s*", m.group(1)):
            a, _, b = part.partition("-")
            nums += range(int(a), int(b) + 1) if b else [int(a)]
        return "".join(f"[{n}]" for n in nums[:10])

    return re.sub(r"\[(\d{1,2}(?:\s*[-,]\s*\d{1,2})+)\]", expand, text)


def format_history(history: list[tuple[str, str]], turns: int = 3, max_chars: int = 400) -> str:
    """history: [(user question, assistant answer), ...] oldest first."""
    lines = []
    for q, a in history[-turns:]:
        a = re.sub(r"\s*\[\d{1,2}\]", "", a).strip()  # citation markers mean nothing out of context
        lines.append(f"User: {q}\nAssistant: {a[:max_chars]}{'…' if len(a) > max_chars else ''}")
    return "\n\n".join(lines) or "(no earlier messages)"


def _parse_json(text: str) -> dict:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return {}
    try:
        data = json.loads(m.group(0))
    except json.JSONDecodeError:
        return {}
    return data if isinstance(data, dict) else {}


def rewrite_query(question: str, llm: BaseChatModel, history: list[tuple[str, str]] | None = None,
                  n_queries: int = 2) -> tuple[str, list[str]]:
    """Return (standalone question, alternative queries). Falls back to the raw question on any error."""
    try:
        msg = (REWRITE_PROMPT | llm).invoke(
            {"history": format_history(history or []), "question": question, "n": n_queries}
        )
        data = _parse_json(msg.content)
    except Exception as e:  # e.g. rate limit: degrade to plain retrieval rather than failing the answer
        log.warning("query rewrite failed, searching the raw question: %s", str(e)[:200])
        return question, []
    standalone = str(data.get("standalone") or "").strip() or question
    if len(standalone) > 400:  # the model answered instead of rewriting
        standalone = question
    queries = [str(q).strip() for q in data.get("queries", []) if str(q).strip()][:n_queries]
    return standalone, queries


def answer(question: str, retriever: Retriever, llm: BaseChatModel, k: int = 5,
           mode: str = "hybrid", rerank: bool = True, history: list[tuple[str, str]] | None = None,
           expand: bool = False, uploads: MemoryIndex | None = None, scope: str = "all",
           rewriter: BaseChatModel | None = None) -> Answer:
    """rewriter: optional smaller model for the rewrite step (defaults to ``llm``)."""
    standalone, queries = question, []
    if history or expand:
        standalone, queries = rewrite_query(question, rewriter or llm, history, n_queries=2 if expand else 0)
        if not expand:
            queries = []
    hits = retriever.search(standalone, k=k, mode=mode, rerank=rerank, extra_queries=queries,
                            uploads=uploads, scope=scope)
    if not hits:
        return Answer(question, NOT_FOUND, [], standalone, queries)
    msg = (PROMPT | llm).invoke({"context": format_context(hits), "question": standalone})
    return Answer(question, normalize_citations(msg.content.strip()), hits, standalone, queries)
