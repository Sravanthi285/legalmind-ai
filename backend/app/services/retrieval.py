from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

from app.schemas.api_schemas import ROLE_HIERARCHY
from app.services.bm25_index import BM25Hit, get_bm25_index
from app.services.embeddings import get_embedding_service
from app.services.vector_store import VectorHit, get_vector_store


@dataclass
class RetrievedChunk:
    chunk_id: str
    document_id: str
    filename: str
    page_number: int
    section_title: str
    access_level: str
    text: str
    vector_score: Optional[float]
    bm25_score: Optional[float]
    rrf_score: float
    rerank_score: Optional[float] = None


def reciprocal_rank_fusion(
    vector_hits: List[VectorHit],
    bm25_hits: List[BM25Hit],
    rrf_k: int = 60,
    top_k: int = 6,
) -> List[RetrievedChunk]:
    """Combine dense vector & sparse BM25 rankings using Reciprocal Rank Fusion (RRF).

    Formula:
        RRF(d) = sum_{r in rankers} 1 / (k + rank_r(d))

    Why RRF?
    - Vector cosine scores (0..1) and BM25 scores (0..∞) live on completely different scales.
    - RRF only uses *rank position*, so no brittle score normalization is required!
    - Documents found near the top by BOTH keyword and semantic search float cleanly to #1.
    """
    merged: Dict[str, dict] = {}

    for rank, hit in enumerate(vector_hits, start=1):
        p = hit.payload
        merged[hit.chunk_id] = {
            "chunk_id": hit.chunk_id,
            "document_id": p.get("document_id", ""),
            "filename": p.get("filename", "Unknown"),
            "page_number": int(p.get("page_number", 1)),
            "section_title": p.get("section_title", ""),
            "access_level": p.get("access_level", "public"),
            "text": p.get("text", ""),
            "vector_score": round(hit.score, 4),
            "bm25_score": None,
            "rrf_score": 1.0 / (rrf_k + rank),
        }

    for rank, hit in enumerate(bm25_hits, start=1):
        e = hit.entry
        contrib = 1.0 / (rrf_k + rank)
        if hit.chunk_id in merged:
            merged[hit.chunk_id]["bm25_score"] = round(hit.score, 4)
            merged[hit.chunk_id]["rrf_score"] += contrib
        else:
            merged[hit.chunk_id] = {
                "chunk_id": hit.chunk_id,
                "document_id": e.document_id,
                "filename": e.filename,
                "page_number": e.page_number,
                "section_title": e.section_title,
                "access_level": e.access_level,
                "text": e.text,
                "vector_score": None,
                "bm25_score": round(hit.score, 4),
                "rrf_score": contrib,
            }

    ranked = sorted(merged.values(), key=lambda x: x["rrf_score"], reverse=True)[:top_k]
    return [
        RetrievedChunk(
            chunk_id=r["chunk_id"],
            document_id=r["document_id"],
            filename=r["filename"],
            page_number=r["page_number"],
            section_title=r["section_title"],
            access_level=r["access_level"],
            text=r["text"],
            vector_score=r["vector_score"],
            bm25_score=r["bm25_score"],
            rrf_score=round(r["rrf_score"], 5),
        )
        for r in ranked
    ]


def retrieve_chunks(
    query: str,
    user_role: str = "admin",
    search_mode: str = "hybrid",
    vector_top_k: int = 15,
    bm25_top_k: int = 15,
    final_top_k: int = 6,
    rrf_k: int = 60,
    document_ids: Optional[List[str]] = None,
) -> List[RetrievedChunk]:
    """Run RBAC-filtered hybrid, vector-only, or BM25-only retrieval."""
    allowed_levels = ROLE_HIERARCHY.get(user_role, ["public"])

    vector_hits: List[VectorHit] = []
    bm25_hits: List[BM25Hit] = []

    if search_mode in ("hybrid", "vector"):
        q_vec = get_embedding_service().embed_query(query)
        vector_hits = get_vector_store().search(
            query_vector=q_vec,
            top_k=vector_top_k,
            allowed_access_levels=allowed_levels,
            document_ids=document_ids,
        )

    if search_mode in ("hybrid", "bm25"):
        bm25_hits = get_bm25_index().search(
            query=query,
            top_k=bm25_top_k,
            allowed_access_levels=allowed_levels,
            document_ids=document_ids,
        )

    return reciprocal_rank_fusion(
        vector_hits=vector_hits,
        bm25_hits=bm25_hits,
        rrf_k=rrf_k,
        top_k=final_top_k,
    )
