from __future__ import annotations

import logging
import threading
import uuid
from dataclasses import dataclass
from typing import List, Optional

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchAny,
    PointStruct,
    VectorParams,
)

from app.core.config import get_settings

logger = logging.getLogger(__name__)


@dataclass
class VectorHit:
    chunk_id: str
    score: float
    payload: dict


class VectorStore:
    """Qdrant wrapper supporting local disk mode (dev) & Qdrant Cloud (deploy).

    Why Qdrant?
    - Runs locally on disk (`path="./data/qdrant"`) with zero Docker setup.
    - Supports native payload metadata filtering (`access_level`, `document_id`),
      so RBAC runs *inside* the vector search before any unauthorized chunk reaches the LLM.
    - Swaps to Qdrant Cloud free tier with just two `.env` variables.
    """

    def __init__(self, collection: str, path: str, url: str = "", api_key: str = "", dim: int = 384):
        self.collection = collection
        self.dim = dim
        self._lock = threading.Lock()
        if url:
            self.client = QdrantClient(url=url, api_key=api_key or None)
            self.mode = "cloud"
        else:
            self.client = QdrantClient(path=path)
            self.mode = "local"
        self._ensure_collection(dim)

    def _ensure_collection(self, dim: int) -> None:
        existing = [c.name for c in self.client.get_collections().collections]
        if self.collection not in existing:
            self.client.create_collection(
                collection_name=self.collection,
                vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
            )
            logger.info("Created Qdrant collection '%s' (dim=%d, mode=%s)", self.collection, dim, self.mode)

    @staticmethod
    def _point_id(chunk_id: str) -> str:
        # Qdrant expects a UUID string or uint64; deterministic UUID5 keeps upserts idempotent
        return str(uuid.uuid5(uuid.NAMESPACE_DNS, f"legalmind:{chunk_id}"))

    def upsert_chunks(
        self,
        chunk_ids: List[str],
        vectors: List[List[float]],
        payloads: List[dict],
    ) -> None:
        if not chunk_ids:
            return
        with self._lock:
            self._ensure_collection(len(vectors[0]))
            points = [
                PointStruct(id=self._point_id(cid), vector=vec, payload={**payload, "chunk_id": cid})
                for cid, vec, payload in zip(chunk_ids, vectors, payloads)
            ]
            self.client.upsert(collection_name=self.collection, points=points)

    def delete_by_document(self, document_id: str) -> None:
        with self._lock:
            self.client.delete(
                collection_name=self.collection,
                points_selector=Filter(
                    must=[FieldCondition(key="document_id", match=MatchAny(any=[document_id]))]
                ),
            )

    def search(
        self,
        query_vector: List[float],
        top_k: int = 15,
        allowed_access_levels: Optional[List[str]] = None,
        document_ids: Optional[List[str]] = None,
    ) -> List[VectorHit]:
        must_conditions = []
        if allowed_access_levels is not None:
            must_conditions.append(
                FieldCondition(key="access_level", match=MatchAny(any=allowed_access_levels))
            )
        if document_ids:
            must_conditions.append(
                FieldCondition(key="document_id", match=MatchAny(any=document_ids))
            )

        query_filter = Filter(must=must_conditions) if must_conditions else None

        # Compatible with both newer `query_points` (qdrant-client >= 1.12) and older `search`
        if hasattr(self.client, "query_points"):
            response = self.client.query_points(
                collection_name=self.collection,
                query=query_vector,
                query_filter=query_filter,
                limit=top_k,
                with_payload=True,
            )
            results = response.points
        else:
            results = self.client.search(
                collection_name=self.collection,
                query_vector=query_vector,
                query_filter=query_filter,
                limit=top_k,
                with_payload=True,
            )

        hits: List[VectorHit] = []
        for point in results:
            payload = point.payload or {}
            hits.append(
                VectorHit(
                    chunk_id=str(payload.get("chunk_id", point.id)),
                    score=float(point.score),
                    payload=payload,
                )
            )
        return hits

    def count(self) -> int:
        try:
            info = self.client.get_collection(self.collection)
            return int(info.points_count or 0)
        except Exception:
            return 0


_vector_store: VectorStore | None = None


def get_vector_store() -> VectorStore:
    global _vector_store
    if _vector_store is None:
        settings = get_settings()
        _vector_store = VectorStore(
            collection=settings.qdrant_collection,
            path=str(settings.resolved_qdrant_path),
            url=settings.qdrant_url,
            api_key=settings.qdrant_api_key,
        )
    return _vector_store
