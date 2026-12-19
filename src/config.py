"""Central settings, read from environment variables / .env."""
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")


@dataclass(frozen=True)
class Settings:
    pdf_dir: Path = Path(os.getenv("PDF_DIR", ROOT / "data" / "pdfs"))
    index_dir: Path = Path(os.getenv("INDEX_DIR", ROOT / "data" / "index"))
    collection: str = "manuals"

    chunk_tokens: int = int(os.getenv("CHUNK_TOKENS", 500))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", 80))

    embed_model: str = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
    # bge models expect this prefix on queries (not on passages)
    query_prefix: str = os.getenv(
        "QUERY_PREFIX", "Represent this sentence for searching relevant passages: "
    )
    rerank_model: str = os.getenv("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
    # Query-time models are small; keep them on CPU so the GPU stays free for the Ollama LLM
    query_device: str = os.getenv("QUERY_DEVICE", "cpu")

    llm_provider: str = os.getenv("LLM_PROVIDER", "ollama")
    llm_model: str = os.getenv("LLM_MODEL", "llama3.2:3b")
    judge_provider: str = os.getenv("JUDGE_PROVIDER", os.getenv("LLM_PROVIDER", "ollama"))
    judge_model: str = os.getenv("JUDGE_MODEL", os.getenv("LLM_MODEL", "llama3.2:3b"))
    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    # Optional separate (smaller, cheaper) model for query rewriting; empty = use the answer model
    rewrite_model: str = os.getenv("REWRITE_MODEL", "")

    # Public demo mode (Hugging Face Space): cloud LLM only + usage limits that protect the API quota.
    # Each question costs up to 2 LLM calls (rewrite + answer); 400/day = at most 800 calls, which fits a
    # 1,000 requests/day free tier. The hourly cap spreads that budget over the day.
    demo_mode: bool = os.getenv("DEMO_MODE", "0").lower() in ("1", "true", "yes")
    demo_questions_per_session: int = int(os.getenv("DEMO_QUESTIONS_PER_SESSION", 20))
    demo_questions_per_hour: int = int(os.getenv("DEMO_QUESTIONS_PER_HOUR", 30))
    demo_questions_per_day: int = int(os.getenv("DEMO_QUESTIONS_PER_DAY", 400))

    # Uploads are indexed in memory for the current session only
    upload_max_mb: int = int(os.getenv("UPLOAD_MAX_MB", 25))
    upload_max_pages: int = int(os.getenv("UPLOAD_MAX_PAGES", 300))
    upload_max_files: int = int(os.getenv("UPLOAD_MAX_FILES", 3))

    @property
    def chunks_path(self) -> Path:
        return self.index_dir / "chunks.jsonl"

    @property
    def chroma_dir(self) -> Path:
        return self.index_dir / "chroma"


settings = Settings()
