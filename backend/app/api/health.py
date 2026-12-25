from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.database import get_db
from app.models.db_models import Chunk, Document
from app.schemas.api_schemas import HealthOut
from app.services.cache import get_cache
from app.services.llm_client import LLMClient
from app.services.parsers import is_ocr_available
from app.services.vector_store import get_vector_store

router = APIRouter(prefix="/api", tags=["health"])


@router.get("/health", response_model=HealthOut)
def health(db: Session = Depends(get_db)) -> HealthOut:
    settings = get_settings()
    llm = LLMClient(settings)
    available = llm.available_providers()
    vs = get_vector_store()
    cache = get_cache()

    doc_count = db.query(Document).count()
    chunk_count = db.query(Chunk).count()

    return HealthOut(
        status="ok",
        app=settings.app_name,
        version=settings.app_version,
        llm_provider=settings.llm_provider,
        llm_configured=bool(available),
        available_providers=available,
        embedding_model=settings.embedding_model,
        embedding_mock_mode=settings.embedding_offline_mock,
        qdrant_mode=vs.mode,
        vector_count=vs.count(),
        document_count=doc_count,
        chunk_count=chunk_count,
        cache_backend=cache.backend,
        ocr_available=is_ocr_available(),
        reranker_model=settings.reranker_model,
        auth_required=settings.auth_required,
        prompt_guard_enabled=settings.enable_prompt_guard,
    )
