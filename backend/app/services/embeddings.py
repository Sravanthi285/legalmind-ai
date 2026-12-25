from __future__ import annotations

import hashlib
import math
import re
import threading
from typing import List

from app.core.config import get_settings

_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+")


def _hash_embed(text: str, dim: int = 384) -> List[float]:
    """Deterministic lightweight fallback vector (for unit tests / offline CI only)."""
    vec = [0.0] * dim
    tokens = _TOKEN_RE.findall(text.lower())
    if not tokens:
        return vec
    for tok in tokens:
        h = int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16)
        idx = h % dim
        sign = 1.0 if ((h >> 8) & 1) == 0 else -1.0
        vec[idx] += sign
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


class EmbeddingService:
    """Lazy-loaded Hugging Face embeddings via FastEmbed (ONNX CPU runtime).

    Why FastEmbed instead of PyTorch `sentence-transformers`?
    - Uses real Hugging Face models (`BAAI/bge-small-en-v1.5`, 384 dims).
    - Runs on ONNX Runtime: ~10x lighter on disk & RAM — ideal for 8 GB RAM laptops!
    - Zero API cost forever.
    """

    def __init__(self, model_name: str, offline_mock: bool = False):
        self.model_name = model_name
        self.offline_mock = offline_mock
        self._model = None
        self._dim: int = 384
        self._lock = threading.Lock()

    def _ensure_model(self):
        if self.offline_mock:
            return
        if self._model is None:
            with self._lock:
                if self._model is None:
                    from fastembed import TextEmbedding

                    self._model = TextEmbedding(model_name=self.model_name)

    @property
    def dim(self) -> int:
        return self._dim

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        if self.offline_mock:
            return [_hash_embed(t, self._dim) for t in texts]
        self._ensure_model()
        vectors = [vec.tolist() for vec in self._model.embed(texts)]
        if vectors:
            self._dim = len(vectors[0])
        return vectors

    def embed_query(self, query: str) -> List[float]:
        # BGE retrieval models perform slightly better with the query instruction prefix
        prefixed = query
        if "bge" in self.model_name.lower() and not self.offline_mock:
            prefixed = f"Represent this sentence for searching relevant passages: {query}"
        return self.embed_documents([prefixed])[0]


_embedding_service: EmbeddingService | None = None


def get_embedding_service() -> EmbeddingService:
    global _embedding_service
    if _embedding_service is None:
        settings = get_settings()
        _embedding_service = EmbeddingService(
            model_name=settings.embedding_model,
            offline_mock=settings.embedding_offline_mock,
        )
    return _embedding_service
