from __future__ import annotations

import logging
import re
import uuid
from pathlib import Path
from typing import List, Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from sqlalchemy.orm import Session

from app.api.auth import get_optional_user, resolve_effective_role
from app.core.config import get_settings
from app.core.database import get_db
from app.models.db_models import Chunk, Document, User
from app.schemas.api_schemas import DocumentOut, ROLE_HIERARCHY, UrlIngestRequest
from app.services.bm25_index import sync_bm25_from_db
from app.services.cache import get_cache
from app.services.chunker import chunk_pages
from app.services.embeddings import get_embedding_service
from app.services.parsers import ParsedDocument, parse_file, parse_url
from app.services.vector_store import get_vector_store

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/documents", tags=["documents"])

ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}
ALLOWED_ACCESS_LEVELS = {"public", "associate", "partner", "admin"}


def _safe_filename(name: str) -> str:
    base = Path(name or "document.txt").name
    cleaned = re.sub(r"[^a-zA-Z0-9._\- ()]", "_", base).strip()
    return cleaned or "document.txt"


def _index_parsed_document(
    db: Session,
    filename: str,
    source_ref: str,
    access_level: str,
    parsed: ParsedDocument,
    file_size_bytes: int,
) -> Document:
    settings = get_settings()
    if not parsed.pages:
        raise HTTPException(
            status_code=422,
            detail="No readable text found. If this is a scanned PDF, enable RapidOCR in requirements.txt.",
        )

    chunks = chunk_pages(
        parsed.pages,
        chunk_size_chars=settings.chunk_size_chars,
        overlap_chars=settings.chunk_overlap_chars,
    )
    if not chunks:
        raise HTTPException(status_code=422, detail="Document produced zero indexable chunks.")

    doc = Document(
        id=uuid.uuid4().hex,
        filename=filename,
        source_type=parsed.source_type,
        source_ref=source_ref,
        access_level=access_level,
        page_count=len(parsed.pages),
        chunk_count=len(chunks),
        ocr_used=parsed.ocr_used,
        file_size_bytes=file_size_bytes,
        status="ready",
    )
    db.add(doc)

    chunk_rows: List[Chunk] = []
    texts_to_embed: List[str] = []
    payloads: List[dict] = []

    for c in chunks:
        cid = uuid.uuid4().hex
        row = Chunk(
            id=cid,
            document_id=doc.id,
            chunk_index=c.chunk_index,
            page_number=c.page_number,
            section_title=c.section_title,
            access_level=access_level,
            text=c.text,
            char_count=len(c.text),
        )
        chunk_rows.append(row)
        db.add(row)

        embed_input = f"{c.section_title}\n{c.text}" if c.section_title else c.text
        texts_to_embed.append(embed_input)
        payloads.append(
            {
                "document_id": doc.id,
                "filename": filename,
                "chunk_index": c.chunk_index,
                "page_number": c.page_number,
                "section_title": c.section_title,
                "access_level": access_level,
                "text": c.text,
            }
        )

    # Embed & upsert into Qdrant BEFORE committing SQLite so both stores stay consistent
    vectors = get_embedding_service().embed_documents(texts_to_embed)
    get_vector_store().upsert_chunks(
        chunk_ids=[r.id for r in chunk_rows],
        vectors=vectors,
        payloads=payloads,
    )

    db.commit()
    db.refresh(doc)

    # Refresh BM25 keyword index & clear stale cached answers
    sync_bm25_from_db(db)
    get_cache().clear()
    logger.info("Indexed '%s' (%d pages, %d chunks, role=%s)", filename, doc.page_count, doc.chunk_count, access_level)
    return doc


@router.get("", response_model=List[DocumentOut])
def list_documents(
    db: Session = Depends(get_db),
    current_user: Optional[User] = Depends(get_optional_user),
) -> List[Document]:
    query = db.query(Document)
    # When signed in via JWT, only list documents this user's role is authorized to see
    if current_user is not None:
        allowed = ROLE_HIERARCHY.get(current_user.role, ["public"])
        query = query.filter(Document.access_level.in_(allowed))
    return query.order_by(Document.created_at.desc()).all()


@router.post("/upload", response_model=List[DocumentOut])
async def upload_documents(
    files: List[UploadFile] = File(...),
    access_level: str = Form("public"),
    db: Session = Depends(get_db),
    current_user: Optional[User] = Depends(get_optional_user),
) -> List[Document]:
    settings = get_settings()
    if settings.auth_required and current_user is None:
        raise HTTPException(status_code=401, detail="Sign in required to upload documents.")
    level = access_level.strip().lower()
    if level not in ALLOWED_ACCESS_LEVELS:
        raise HTTPException(status_code=400, detail=f"Invalid access_level '{access_level}'.")
    if current_user is not None:
        allowed = ROLE_HIERARCHY.get(current_user.role, ["public"])
        if level not in allowed:
            raise HTTPException(
                status_code=403,
                detail=f"Role '{current_user.role}' cannot upload '{level}' restricted documents.",
            )
    if not files:
        raise HTTPException(status_code=400, detail="Please attach at least one file.")

    max_bytes = settings.max_upload_mb * 1024 * 1024
    ingested: List[Document] = []

    for upload in files:
        safe_name = _safe_filename(upload.filename or "document.txt")
        ext = Path(safe_name).suffix.lower()
        if ext not in ALLOWED_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file '{safe_name}'. Allowed: PDF, DOCX, TXT, MD.",
            )

        data = await upload.read()
        if len(data) > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"File '{safe_name}' exceeds {settings.max_upload_mb} MB limit.",
            )
        if not data:
            raise HTTPException(status_code=400, detail=f"File '{safe_name}' is empty.")

        dest = settings.resolved_upload_dir / f"{uuid.uuid4().hex}_{safe_name}"
        dest.write_bytes(data)

        try:
            parsed = parse_file(dest, enable_ocr=settings.enable_ocr)
            doc = _index_parsed_document(
                db=db,
                filename=safe_name,
                source_ref=str(dest.name),
                access_level=level,
                parsed=parsed,
                file_size_bytes=len(data),
            )
            ingested.append(doc)
        except HTTPException:
            dest.unlink(missing_ok=True)
            raise
        except Exception as exc:
            dest.unlink(missing_ok=True)
            db.rollback()
            logger.exception("Failed to ingest %s", safe_name)
            raise HTTPException(status_code=500, detail=f"Failed to process '{safe_name}': {exc}")

    return ingested


@router.post("/url", response_model=DocumentOut)
def ingest_url(payload: UrlIngestRequest, db: Session = Depends(get_db)) -> Document:
    try:
        title, parsed = parse_url(payload.url)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Failed to fetch URL: {exc}")

    display_name = (payload.title or title).strip()[:200] or payload.url
    byte_estimate = sum(len(p.text.encode("utf-8")) for p in parsed.pages)
    return _index_parsed_document(
        db=db,
        filename=display_name,
        source_ref=payload.url,
        access_level=payload.access_level,
        parsed=parsed,
        file_size_bytes=byte_estimate,
    )


@router.delete("/{document_id}")
def delete_document(
    document_id: str,
    db: Session = Depends(get_db),
    current_user: Optional[User] = Depends(get_optional_user),
) -> dict:
    resolve_effective_role("public", current_user)
    doc = db.query(Document).filter(Document.id == document_id).first()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")
    if current_user is not None and current_user.role not in ("admin", "partner"):
        raise HTTPException(status_code=403, detail="Only Partner or Admin roles can delete documents.")

    # Remove vectors first, then stored file, then DB rows (cascade deletes chunks)
    try:
        get_vector_store().delete_by_document(document_id)
    except Exception as exc:
        logger.warning("Failed to delete Qdrant vectors for %s: %s", document_id, exc)

    if doc.source_type != "url" and doc.source_ref:
        settings = get_settings()
        file_path = settings.resolved_upload_dir / doc.source_ref
        file_path.unlink(missing_ok=True)

    db.delete(doc)
    db.commit()

    sync_bm25_from_db(db)
    get_cache().clear()
    return {"deleted": True, "id": document_id}
