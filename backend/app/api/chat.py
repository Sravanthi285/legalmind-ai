from __future__ import annotations

import json
import logging
import time
import uuid
from datetime import datetime, timezone
from typing import Iterator, List, Optional

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

from app.api.auth import get_optional_user, resolve_effective_role
from app.core.config import get_settings
from app.core.database import SessionLocal, get_db
from app.models.db_models import ChatMessage, ChatSession, QueryMetric, User
from app.schemas.api_schemas import (
    ChatMessageOut,
    ChatRequest,
    ChatSessionDetail,
    ChatSessionOut,
    CitationOut,
    ResponseMetrics,
)
from app.services.cache import get_cache
from app.services.guardrails import check_prompt_injection, verify_groundedness
from app.services.llm_client import LLMClient, LLMNotConfiguredError
from app.services.query_rewriter import rewrite_query
from app.services.rag_pipeline import (
    build_citations,
    build_messages,
    format_retrieval_only_preview,
    is_refusal_answer,
)
from app.services.reranker import get_reranker
from app.services.retrieval import retrieve_chunks

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["chat"])


def _sse_event(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _get_or_create_session(db: Session, session_id: str | None, first_query: str) -> ChatSession:
    if session_id:
        existing = db.query(ChatSession).filter(ChatSession.id == session_id).first()
        if existing:
            return existing

    title = first_query.strip().replace("\n", " ")[:64] or "New conversation"
    session = ChatSession(id=uuid.uuid4().hex, title=title)
    db.add(session)
    db.commit()
    db.refresh(session)
    return session


@router.get("/sessions", response_model=List[ChatSessionOut])
def list_sessions(db: Session = Depends(get_db)) -> List[ChatSessionOut]:
    sessions = db.query(ChatSession).order_by(ChatSession.updated_at.desc()).all()
    return [
        ChatSessionOut(
            id=s.id,
            title=s.title,
            created_at=s.created_at,
            updated_at=s.updated_at,
            message_count=len(s.messages),
        )
        for s in sessions
    ]


@router.get("/sessions/{session_id}", response_model=ChatSessionDetail)
def get_session(session_id: str, db: Session = Depends(get_db)) -> ChatSessionDetail:
    session = db.query(ChatSession).filter(ChatSession.id == session_id).first()
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")

    messages_out: List[ChatMessageOut] = []
    for m in session.messages:
        raw_citations = json.loads(m.citations_json) if m.citations_json else []
        raw_metrics = json.loads(m.metrics_json) if m.metrics_json else {}
        messages_out.append(
            ChatMessageOut(
                id=m.id,
                role=m.role,
                content=m.content,
                citations=[CitationOut(**c) for c in raw_citations],
                metrics=ResponseMetrics(**raw_metrics) if raw_metrics else None,
                created_at=m.created_at,
            )
        )

    return ChatSessionDetail(
        id=session.id,
        title=session.title,
        created_at=session.created_at,
        updated_at=session.updated_at,
        messages=messages_out,
    )


@router.delete("/sessions/{session_id}")
def delete_session(session_id: str, db: Session = Depends(get_db)) -> dict:
    session = db.query(ChatSession).filter(ChatSession.id == session_id).first()
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")
    db.delete(session)
    db.commit()
    return {"deleted": True, "id": session_id}


@router.post("/chat/stream")
def stream_chat(
    payload: ChatRequest,
    db: Session = Depends(get_db),
    current_user: Optional[User] = Depends(get_optional_user),
):
    """Stream a grounded, cited RAG response over Server-Sent Events (SSE).

    Enforces:
    1. Server-side JWT RBAC (when signed in, never trusts client-supplied `user_role`).
    2. Two-layer prompt-injection defense (regex + Groq Prompt Guard 2).
    3. Groundedness & numeric citation verification on every answer.
    """
    settings = get_settings()
    effective_role = resolve_effective_role(payload.user_role, current_user)
    session = _get_or_create_session(db, payload.session_id, payload.query)

    # Snapshot conversation history before appending the new user message
    history = [{"role": m.role, "content": m.content} for m in session.messages[-4:]]

    user_msg = ChatMessage(
        id=uuid.uuid4().hex,
        session_id=session.id,
        role="user",
        content=payload.query,
    )
    session.updated_at = datetime.now(timezone.utc)
    db.add(user_msg)
    db.commit()

    session_id = session.id
    top_k = payload.top_k or settings.final_top_k
    use_reranker = bool(payload.use_reranker)
    cache = get_cache()
    cache_key = cache.make_key(
        "rag",
        {
            "query": payload.query.strip().lower(),
            "role": effective_role,
            "mode": payload.search_mode,
            "rerank": use_reranker,
            "top_k": top_k,
            "doc_ids": sorted(payload.document_ids or []),
            "has_history": bool(history),
        },
    )

    def _event_generator() -> Iterator[str]:
        t_start = time.perf_counter()
        # Use a dedicated DB session for the generator lifetime
        gen_db = SessionLocal()
        try:
            # 0. Prompt Injection Safeguard (runs BEFORE cache, retrieval, or LLM!)
            guard = check_prompt_injection(payload.query, settings)
            if guard.blocked:
                refusal = (
                    f"**Request blocked by Prompt Guard:** {guard.reason} "
                    "Please rephrase your question to ask about the contents of your authorized documents."
                )
                yield _sse_event("meta", {"session_id": session_id, "citations": [], "rewritten_query": None})
                yield _sse_event("token", {"text": refusal})
                total_ms = round((time.perf_counter() - t_start) * 1000, 1)
                metrics = {
                    "provider": "prompt-guard",
                    "model": guard.detector,
                    "search_mode": payload.search_mode,
                    "user_role": effective_role,
                    "cache_hit": False,
                    "used_reranker": False,
                    "rewritten_query": None,
                    "guardrail_blocked": True,
                    "guardrail_detector": guard.detector,
                    "groundedness_status": "refused",
                    "groundedness_score": 1.0,
                    "groundedness_note": guard.reason,
                    "retrieval_ms": 0.0,
                    "rerank_ms": 0.0,
                    "ttft_ms": total_ms,
                    "total_ms": total_ms,
                    "retrieved_chunks": 0,
                }
                msg_id = _save_assistant_message(gen_db, session_id, refusal, [], metrics)
                yield _sse_event("done", {"message_id": msg_id, "metrics": metrics, "citations": []})
                return

            # 1. Cache lookup (only for fresh standalone questions so follow-ups stay contextual)
            if payload.use_cache and not history:
                cached = cache.get(cache_key)
                if cached:
                    citations = cached["citations"]
                    answer = cached["answer"]
                    yield _sse_event("meta", {"session_id": session_id, "citations": citations, "rewritten_query": None})
                    yield _sse_event("token", {"text": answer})
                    total_ms = round((time.perf_counter() - t_start) * 1000, 1)
                    metrics = {
                        "provider": cached.get("provider", "cache"),
                        "model": cached.get("model", "cached"),
                        "search_mode": payload.search_mode,
                        "user_role": effective_role,
                        "cache_hit": True,
                        "used_reranker": use_reranker,
                        "rewritten_query": None,
                        "guardrail_blocked": False,
                        "guardrail_detector": guard.detector,
                        "groundedness_status": cached.get("groundedness_status", "grounded"),
                        "groundedness_score": cached.get("groundedness_score", 1.0),
                        "groundedness_note": cached.get("groundedness_note", "Served from verified cache."),
                        "retrieval_ms": 0.0,
                        "rerank_ms": 0.0,
                        "ttft_ms": total_ms,
                        "total_ms": total_ms,
                        "retrieved_chunks": len(citations),
                    }
                    msg_id = _save_assistant_message(gen_db, session_id, answer, citations, metrics)
                    yield _sse_event("done", {"message_id": msg_id, "metrics": metrics, "citations": citations})
                    return

            # 1.5 Conversational query rewriting for multi-turn follow-up questions
            effective_query = payload.query
            rewritten_query_display: str | None = None
            if payload.use_query_rewrite and settings.enable_query_rewrite and history:
                rewritten, was_rewritten = rewrite_query(payload.query, history, LLMClient(settings))
                if was_rewritten:
                    effective_query = rewritten
                    rewritten_query_display = rewritten

            # 2. Hybrid Retrieval (BM25 + Qdrant Vector + RRF + RBAC payload filter)
            t_ret = time.perf_counter()
            candidate_k = max(settings.reranker_candidate_k, top_k) if use_reranker else top_k
            chunks = retrieve_chunks(
                query=effective_query,
                user_role=effective_role,
                search_mode=payload.search_mode,
                vector_top_k=settings.vector_top_k,
                bm25_top_k=settings.bm25_top_k,
                final_top_k=candidate_k,
                rrf_k=settings.rrf_k,
                document_ids=payload.document_ids,
            )
            retrieval_ms = round((time.perf_counter() - t_ret) * 1000, 1)

            # 2.5 Cross-Encoder Reranking (two-stage precision boost)
            rerank_ms = 0.0
            used_reranker_actual = False
            if use_reranker and len(chunks) > 1:
                t_rr = time.perf_counter()
                chunks = get_reranker().rerank(effective_query, chunks, top_k=top_k)
                rerank_ms = round((time.perf_counter() - t_rr) * 1000, 1)
                used_reranker_actual = True
            else:
                chunks = chunks[:top_k]

            citations_out = build_citations(chunks)
            citations_dicts = [c.model_dump() for c in citations_out]
            yield _sse_event(
                "meta",
                {
                    "session_id": session_id,
                    "citations": citations_dicts,
                    "rewritten_query": rewritten_query_display,
                },
            )

            # 3. Honest refusal when no authorized chunks are found
            if not chunks:
                answer = (
                    "I could not find sufficient information in the authorized documents "
                    f"(role: **{effective_role}**) to answer this question. "
                    "Try uploading a document or checking your access level."
                )
                yield _sse_event("token", {"text": answer})
                total_ms = round((time.perf_counter() - t_start) * 1000, 1)
                metrics = {
                    "provider": "guard",
                    "model": "no-context-refusal",
                    "search_mode": payload.search_mode,
                    "user_role": effective_role,
                    "cache_hit": False,
                    "used_reranker": used_reranker_actual,
                    "rewritten_query": rewritten_query_display,
                    "guardrail_blocked": False,
                    "guardrail_detector": guard.detector,
                    "groundedness_status": "refused",
                    "groundedness_score": 1.0,
                    "groundedness_note": "No authorized matching chunks found.",
                    "retrieval_ms": retrieval_ms,
                    "rerank_ms": rerank_ms,
                    "ttft_ms": total_ms,
                    "total_ms": total_ms,
                    "retrieved_chunks": 0,
                }
                msg_id = _save_assistant_message(gen_db, session_id, answer, [], metrics)
                yield _sse_event("done", {"message_id": msg_id, "metrics": metrics, "citations": []})
                return

            # 4. Stream grounded LLM answer (Groq primary -> Gemini fallback)
            prompt_messages = build_messages(payload.query, chunks, history)
            llm = LLMClient(settings)
            collected: List[str] = []
            ttft_ms: float | None = None
            provider = "preview"
            model = "retrieval-only"

            try:
                provider, model, token_iter = llm.stream_chat(prompt_messages)
                for tok in token_iter:
                    if ttft_ms is None:
                        ttft_ms = round((time.perf_counter() - t_start) * 1000, 1)
                    collected.append(tok)
                    yield _sse_event("token", {"text": tok})
            except LLMNotConfiguredError:
                preview = format_retrieval_only_preview(payload.query, chunks)
                ttft_ms = round((time.perf_counter() - t_start) * 1000, 1)
                collected.append(preview)
                yield _sse_event("token", {"text": preview})

            answer = "".join(collected).strip()
            refused = provider != "preview" and is_refusal_answer(answer)
            # Clean UX: hide noisy unrelated citation pills when the model properly refused
            saved_citations = [] if refused else citations_dicts
            grounding = verify_groundedness(answer, chunks, is_refusal=refused)
            total_ms = round((time.perf_counter() - t_start) * 1000, 1)
            metrics = {
                "provider": provider,
                "model": model,
                "search_mode": payload.search_mode,
                "user_role": effective_role,
                "cache_hit": False,
                "used_reranker": used_reranker_actual,
                "rewritten_query": rewritten_query_display,
                "guardrail_blocked": False,
                "guardrail_detector": guard.detector,
                "groundedness_status": grounding.status,
                "groundedness_score": grounding.score,
                "groundedness_note": grounding.note,
                "retrieval_ms": retrieval_ms,
                "rerank_ms": rerank_ms,
                "ttft_ms": ttft_ms if ttft_ms is not None else total_ms,
                "total_ms": total_ms,
                "retrieved_chunks": len(saved_citations),
            }

            msg_id = _save_assistant_message(gen_db, session_id, answer, saved_citations, metrics)

            if payload.use_cache and not history and provider != "preview" and answer:
                cache.set(
                    cache_key,
                    {
                        "answer": answer,
                        "citations": saved_citations,
                        "provider": provider,
                        "model": model,
                        "groundedness_status": grounding.status,
                        "groundedness_score": grounding.score,
                        "groundedness_note": grounding.note,
                    },
                )

            yield _sse_event("done", {"message_id": msg_id, "metrics": metrics, "citations": saved_citations})
        except Exception as exc:
            logger.exception("Error while streaming chat response")
            yield _sse_event("error", {"message": str(exc)})
        finally:
            gen_db.close()

    return StreamingResponse(
        _event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


def _save_assistant_message(
    db: Session,
    session_id: str,
    content: str,
    citations: List[dict],
    metrics: dict,
) -> str:
    msg = ChatMessage(
        id=uuid.uuid4().hex,
        session_id=session_id,
        role="assistant",
        content=content,
        citations_json=json.dumps(citations, ensure_ascii=False),
        metrics_json=json.dumps(metrics, ensure_ascii=False),
    )
    db.add(msg)

    metric_row = QueryMetric(
        id=uuid.uuid4().hex,
        session_id=session_id,
        provider=metrics.get("provider", ""),
        model=metrics.get("model", ""),
        user_role=metrics.get("user_role", "public"),
        search_mode=metrics.get("search_mode", "hybrid"),
        cache_hit=bool(metrics.get("cache_hit", False)),
        used_reranker=bool(metrics.get("used_reranker", False)),
        retrieval_ms=float(metrics.get("retrieval_ms", 0.0)),
        rerank_ms=float(metrics.get("rerank_ms", 0.0)),
        ttft_ms=float(metrics.get("ttft_ms", 0.0)),
        total_ms=float(metrics.get("total_ms", 0.0)),
        retrieved_chunks=int(metrics.get("retrieved_chunks", 0)),
    )
    db.add(metric_row)

    session = db.query(ChatSession).filter(ChatSession.id == session_id).first()
    if session:
        session.updated_at = datetime.now(timezone.utc)

    db.commit()
    return msg.id
