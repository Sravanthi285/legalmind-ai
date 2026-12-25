from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import List

from pydantic_settings import BaseSettings, SettingsConfigDict

# Resolve project root so `.env` and `./data` work no matter where uvicorn is launched from
BACKEND_DIR = Path(__file__).resolve().parents[2]
PROJECT_ROOT = BACKEND_DIR.parent


class Settings(BaseSettings):
    """Centralized, environment-driven settings.

    Why Pydantic Settings?
    - Type-validates config at startup (fail fast instead of crashing mid-request).
    - Lets us swap SQLite -> Postgres, Qdrant local -> Qdrant Cloud, and
      Groq <-> Gemini purely through `.env` with zero code changes.
    """

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "LegalMind AI"
    app_version: str = "0.1.0"

    # LLM providers
    llm_provider: str = "groq"
    llm_fallback_provider: str = "gemini"
    groq_api_key: str = ""
    groq_model: str = "llama-3.3-70b-versatile"
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"

    # Embeddings (ONNX via FastEmbed)
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_offline_mock: bool = False

    # Qdrant vector store
    qdrant_path: str = "./data/qdrant"
    qdrant_url: str = ""
    qdrant_api_key: str = ""
    qdrant_collection: str = "legalmind_chunks"

    # Database
    database_url: str = "sqlite:///./data/legalmind.db"

    # Cache
    redis_url: str = ""
    cache_ttl_seconds: int = 300

    # Reranker (lightweight ONNX cross-encoder via FastEmbed)
    reranker_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    enable_reranker_default: bool = True
    reranker_candidate_k: int = 15

    # Conversational query rewriting
    enable_query_rewrite: bool = True

    # Phase 3: Security, Auth & Guardrails
    jwt_secret: str = "dev-only-change-me-in-env-legalmind-secret"
    jwt_expire_minutes: int = 720
    auth_required: bool = False
    enable_prompt_guard: bool = True
    prompt_guard_model: str = "meta-llama/llama-prompt-guard-2-86m"

    # Chunking & retrieval
    chunk_size_chars: int = 1200
    chunk_overlap_chars: int = 200
    vector_top_k: int = 15
    bm25_top_k: int = 15
    final_top_k: int = 6
    rrf_k: int = 60
    min_relevance_score: float = 0.01

    # Files & security
    upload_dir: str = "./data/uploads"
    max_upload_mb: int = 20
    allowed_origins: str = "http://localhost:5173,http://127.0.0.1:5173"
    enable_ocr: bool = True

    def resolve_path(self, raw_path: str) -> Path:
        p = Path(raw_path)
        return p if p.is_absolute() else (PROJECT_ROOT / p).resolve()

    @property
    def resolved_upload_dir(self) -> Path:
        path = self.resolve_path(self.upload_dir)
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def resolved_qdrant_path(self) -> Path:
        path = self.resolve_path(self.qdrant_path)
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def resolved_database_url(self) -> str:
        if self.database_url.startswith("sqlite:///"):
            raw = self.database_url.replace("sqlite:///", "", 1)
            if raw == ":memory:":
                return self.database_url
            db_path = self.resolve_path(raw)
            db_path.parent.mkdir(parents=True, exist_ok=True)
            return f"sqlite:///{db_path.as_posix()}"
        return self.database_url

    @property
    def cors_origins(self) -> List[str]:
        return [o.strip() for o in self.allowed_origins.split(",") if o.strip()]

    @property
    def has_groq(self) -> bool:
        return bool(self.groq_api_key.strip())

    @property
    def has_gemini(self) -> bool:
        return bool(self.gemini_api_key.strip())


@lru_cache
def get_settings() -> Settings:
    return Settings()
