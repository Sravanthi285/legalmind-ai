from __future__ import annotations

import logging
import math
import threading
from typing import List

from app.core.config import get_settings
from app.services.retrieval import RetrievedChunk

logger = logging.getLogger(__name__)


class CrossEncoderReranker:
    """Two-stage retrieval reranker using FastEmbed ONNX (`Xenova/ms-marco-MiniLM-L-6-v2`).

    Why add a cross-encoder after Hybrid Search (BM25 + Vector + RRF)?
    - Bi-encoders (embeddings) encode query and document *separately* — fast, but miss
      fine-grained word interactions (e.g., "survival period" vs "agreement term").
    - A cross-encoder reads `(query, chunk)` *together* inside self-attention, which is
      slower than vector search so we only run it on the top ~15 hybrid candidates!
    - Combining fast hybrid recall + accurate cross-encoder precision is the industry
      standard two-stage RAG architecture.
    """

    def __init__(self, model_name: str, offline_mock: bool = False):
        self.model_name = model_name
        self.offline_mock = offline_mock
        self._model = None
        self._lock = threading.Lock()

    def _ensure_model(self):
        if self.offline_mock:
            return
        if self._model is None:
            with self._lock:
                if self._model is None:
                    from fastembed.rerank.cross_encoder import TextCrossEncoder

                    logger.info("Loading ONNX cross-encoder reranker '%s'…", self.model_name)
                    self._model = TextCrossEncoder(model_name=self.model_name)

    @staticmethod
    def _mock_score(query: str, text: str) -> float:
        """Deterministic lexical-overlap proxy used only in offline unit tests."""
        q_words = {w for w in query.lower().split() if len(w) > 2}
        t_words = set(text.lower().split())
        if not q_words:
            return 0.0
        overlap = len(q_words & t_words) / len(q_words)
        return round(overlap, 4)

    @staticmethod
    def _sigmoid(logit: float) -> float:
        # Clamp to avoid overflow on extreme logits
        x = max(min(float(logit), 20.0), -20.0)
        return round(1.0 / (1.0 + math.exp(-x)), 4)

    def rerank(
        self,
        query: str,
        chunks: List[RetrievedChunk],
        top_k: int = 6,
    ) -> List[RetrievedChunk]:
        if not chunks:
            return []
        if len(chunks) == 1 and self.offline_mock:
            chunks[0].rerank_score = self._mock_score(query, chunks[0].text)
            return chunks[:top_k]

        if self.offline_mock:
            scored = []
            for c in chunks:
                c.rerank_score = self._mock_score(query, f"{c.section_title} {c.text}")
                scored.append(c)
            scored.sort(key=lambda x: (x.rerank_score or 0.0, x.rrf_score), reverse=True)
            return scored[:top_k]

        self._ensure_model()
        docs = [
            f"{c.section_title}\n{c.text}" if c.section_title else c.text
            for c in chunks
        ]
        try:
            raw_scores = list(self._model.rerank(query, docs))
            for c, logit in zip(chunks, raw_scores):
                # Convert raw MS-MARCO logit into an intuitive 0..1 probability for UI display
                c.rerank_score = self._sigmoid(float(logit))
            chunks.sort(key=lambda x: (x.rerank_score or 0.0, x.rrf_score), reverse=True)
        except Exception as exc:
            logger.warning("Reranker failed, falling back to RRF ordering: %s", exc)
        return chunks[:top_k]


_reranker_instance: CrossEncoderReranker | None = None


def get_reranker() -> CrossEncoderReranker:
    global _reranker_instance
    if _reranker_instance is None:
        settings = get_settings()
        _reranker_instance = CrossEncoderReranker(
            model_name=settings.reranker_model,
            offline_mock=settings.embedding_offline_mock,
        )
    return _reranker_instance
