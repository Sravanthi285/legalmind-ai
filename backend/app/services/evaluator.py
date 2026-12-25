from __future__ import annotations

import json
import logging
import re
import time
from pathlib import Path
from typing import Dict, List, Tuple

from app.core.config import BACKEND_DIR, get_settings
from app.schemas.api_schemas import (
    EvalSample,
    EvalSampleDetail,
    EvalStrategySummary,
)
from app.services.llm_client import LLMClient, LLMNotConfiguredError
from app.services.rag_pipeline import build_messages
from app.services.reranker import get_reranker
from app.services.retrieval import RetrievedChunk, retrieve_chunks

logger = logging.getLogger(__name__)

STRATEGY_LABELS: Dict[str, str] = {
    "vector": "Vector Only",
    "bm25": "BM25 Only",
    "hybrid": "Hybrid (RRF)",
    "hybrid_rerank": "Hybrid + Rerank",
}

DEFAULT_DATASET_PATH: Path = BACKEND_DIR / "eval_datasets" / "sample_nda_eval.json"

_JUDGE_SYSTEM = (
    "You are an impartial RAG evaluation judge (following RAGAS metric definitions). "
    "Score each metric strictly between 0.0 and 1.0 and return ONLY a valid JSON object "
    "with these exact numeric keys: faithfulness, answer_relevancy, context_precision, context_recall.\n"
    "- faithfulness: fraction of claims in ANSWER directly supported by CONTEXT.\n"
    "- answer_relevancy: how directly and completely ANSWER addresses QUESTION.\n"
    "- context_precision: whether the most relevant chunks appear at the top of CONTEXT.\n"
    "- context_recall: fraction of facts in GROUND_TRUTH present in CONTEXT.\n"
    "No markdown, no commentary, JSON only."
)

_JSON_RE = re.compile(r"\{[^{}]*\}", re.DOTALL)
_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+")


def load_default_samples() -> List[EvalSample]:
    if not DEFAULT_DATASET_PATH.exists():
        return []
    raw = json.loads(DEFAULT_DATASET_PATH.read_text(encoding="utf-8"))
    return [EvalSample(**item) for item in raw]


def _clamp01(value: float) -> float:
    return round(max(0.0, min(1.0, float(value))), 3)


def _token_overlap_ratio(source: str, target: str) -> float:
    """Simple deterministic fallback score when no LLM judge is reachable."""
    s_tokens = {t for t in _TOKEN_RE.findall(source.lower()) if len(t) > 2}
    t_tokens = {t for t in _TOKEN_RE.findall(target.lower()) if len(t) > 2}
    if not t_tokens:
        return 0.0
    return _clamp01(len(s_tokens & t_tokens) / len(t_tokens))


def _heuristic_scores(
    question: str,
    ground_truth: str,
    answer: str,
    chunks: List[RetrievedChunk],
) -> Tuple[float, float, float, float]:
    context_text = "\n".join(c.text for c in chunks)
    recall = _token_overlap_ratio(context_text, ground_truth)
    faith = _token_overlap_ratio(context_text, answer)
    relevancy = _token_overlap_ratio(answer, ground_truth)
    # Precision proxy: higher weight when top-ranked chunk covers ground truth
    if not chunks:
        precision = 0.0
    else:
        weighted = 0.0
        denom = 0.0
        for rank, c in enumerate(chunks, start=1):
            w = 1.0 / rank
            weighted += w * _token_overlap_ratio(c.text, ground_truth)
            denom += w
        precision = _clamp01(weighted / denom) if denom else 0.0
    return faith, relevancy, precision, recall


def _parse_judge_json(raw: str) -> Dict[str, float] | None:
    match = _JSON_RE.search(raw)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
        keys = ("faithfulness", "answer_relevancy", "context_precision", "context_recall")
        if all(k in data for k in keys):
            return {k: _clamp01(float(data[k])) for k in keys}
    except Exception:
        return None
    return None


def _judge_with_llm(
    question: str,
    ground_truth: str,
    answer: str,
    chunks: List[RetrievedChunk],
    llm: LLMClient,
) -> Tuple[str, str, Tuple[float, float, float, float]]:
    context_block = "\n\n---\n\n".join(
        f"[{i}] ({c.filename}, p.{c.page_number})\n{c.text}"
        for i, c in enumerate(chunks, start=1)
    )
    user_prompt = (
        f"QUESTION: {question}\n\n"
        f"GROUND_TRUTH: {ground_truth}\n\n"
        f"CONTEXT:\n{context_block}\n\n"
        f"ANSWER: {answer}\n\n"
        "Return JSON with faithfulness, answer_relevancy, context_precision, context_recall:"
    )
    messages = [
        {"role": "system", "content": _JUDGE_SYSTEM},
        {"role": "user", "content": user_prompt},
    ]

    try:
        provider, model, token_iter = llm.stream_chat(messages, temperature=0.0)
        raw = "".join(token_iter).strip()
        parsed = _parse_judge_json(raw)
        if parsed:
            return (
                provider,
                model,
                (
                    parsed["faithfulness"],
                    parsed["answer_relevancy"],
                    parsed["context_precision"],
                    parsed["context_recall"],
                ),
            )
    except LLMNotConfiguredError:
        pass
    except Exception as exc:
        logger.warning("LLM judge failed, using lexical fallback metrics: %s", exc)

    return "heuristic", "token-overlap", _heuristic_scores(question, ground_truth, answer, chunks)


def _generate_eval_answer(
    question: str,
    chunks: List[RetrievedChunk],
    llm: LLMClient,
) -> str:
    if not chunks:
        return "I could not find sufficient information in the authorized documents to answer this question."
    messages = build_messages(question, chunks, history=[])
    try:
        _provider, _model, token_iter = llm.stream_chat(messages, temperature=0.0)
        return "".join(token_iter).strip()
    except LLMNotConfiguredError:
        # Offline fallback preview for tests
        return " ".join(c.text[:220] for c in chunks[:2])


def run_evaluation_benchmark(
    samples: List[EvalSample],
    strategies: List[str],
    user_role: str = "admin",
    top_k: int = 4,
) -> Tuple[str, str, List[EvalStrategySummary], List[EvalSampleDetail]]:
    """Run RAGAS-style ablation benchmark across retrieval strategies."""
    settings = get_settings()
    # Prefer Gemini as the evaluation judge when available (strong structured JSON + preserves Groq quota)
    llm_judge = LLMClient(settings)
    if settings.has_gemini:
        judge_settings = settings.model_copy(
            update={"llm_provider": "gemini", "llm_fallback_provider": "groq"}
        )
        llm_judge = LLMClient(judge_settings)

    llm_gen = LLMClient(settings)

    details: List[EvalSampleDetail] = []
    summaries: List[EvalStrategySummary] = []
    last_judge_provider = "heuristic"
    last_judge_model = "token-overlap"

    for strategy in strategies:
        base_mode = "hybrid" if strategy == "hybrid_rerank" else strategy
        use_rerank = strategy == "hybrid_rerank"

        strat_rows: List[EvalSampleDetail] = []
        for sample in samples:
            t_start = time.perf_counter()

            t_ret = time.perf_counter()
            candidate_k = max(settings.reranker_candidate_k, top_k) if use_rerank else top_k
            chunks = retrieve_chunks(
                query=sample.question,
                user_role=user_role,
                search_mode=base_mode,
                vector_top_k=settings.vector_top_k,
                bm25_top_k=settings.bm25_top_k,
                final_top_k=candidate_k,
                rrf_k=settings.rrf_k,
            )
            if use_rerank and chunks:
                chunks = get_reranker().rerank(sample.question, chunks, top_k=top_k)
            retrieval_ms = round((time.perf_counter() - t_ret) * 1000, 1)

            answer = _generate_eval_answer(sample.question, chunks, llm_gen)
            j_provider, j_model, (faith, rel, prec, rec) = _judge_with_llm(
                sample.question,
                sample.ground_truth,
                answer,
                chunks,
                llm_judge,
            )
            last_judge_provider = j_provider
            last_judge_model = j_model

            total_ms = round((time.perf_counter() - t_start) * 1000, 1)
            row = EvalSampleDetail(
                strategy=strategy,
                question=sample.question,
                ground_truth=sample.ground_truth,
                answer=answer,
                sources=[f"{c.filename} (p.{c.page_number})" for c in chunks],
                faithfulness=faith,
                answer_relevancy=rel,
                context_precision=prec,
                context_recall=rec,
                retrieval_ms=retrieval_ms,
                total_ms=total_ms,
            )
            strat_rows.append(row)
            details.append(row)

        n = len(strat_rows) or 1
        avg_f = round(sum(r.faithfulness for r in strat_rows) / n, 3)
        avg_r = round(sum(r.answer_relevancy for r in strat_rows) / n, 3)
        avg_p = round(sum(r.context_precision for r in strat_rows) / n, 3)
        avg_c = round(sum(r.context_recall for r in strat_rows) / n, 3)
        overall = round((avg_f + avg_r + avg_p + avg_c) / 4.0, 3)
        summaries.append(
            EvalStrategySummary(
                strategy=strategy,
                label=STRATEGY_LABELS.get(strategy, strategy),
                faithfulness=avg_f,
                answer_relevancy=avg_r,
                context_precision=avg_p,
                context_recall=avg_c,
                overall_score=overall,
                avg_retrieval_ms=round(sum(r.retrieval_ms for r in strat_rows) / n, 1),
                avg_total_ms=round(sum(r.total_ms for r in strat_rows) / n, 1),
            )
        )

    return last_judge_provider, last_judge_model, summaries, details
