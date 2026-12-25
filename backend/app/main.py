from __future__ import annotations

import logging
from contextlib import asynccontextmanager

# Use OS native certificate store (fixes Windows SSL local-issuer errors cleanly)
try:
    import truststore

    truststore.inject_into_ssl()
except Exception:
    pass

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api import auth, chat, documents, eval as eval_api, health
from app.core.config import get_settings
from app.core.database import SessionLocal, init_db
from app.services.bm25_index import sync_bm25_from_db

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    settings = get_settings()
    init_db()
    # Rebuild in-memory BM25 index from DB chunks so keyword search survives restarts
    db = SessionLocal()
    try:
        auth.seed_demo_users(db)
        count = sync_bm25_from_db(db)
        logger.info("LegalMind AI started — BM25 index synced with %d chunks", count)
    finally:
        db.close()

    if not settings.has_groq and not settings.has_gemini:
        logger.warning(
            "No LLM API key detected in .env. Retrieval works immediately; add GROQ_API_KEY or "
            "GEMINI_API_KEY for generated answers."
        )
    yield


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description="Enterprise RAG Knowledge Assistant — Hybrid Search (BM25 + Qdrant), Streaming & Citations",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(health.router)
    app.include_router(auth.router)
    app.include_router(documents.router)
    app.include_router(chat.router)
    app.include_router(eval_api.router)
    return app


app = create_app()
