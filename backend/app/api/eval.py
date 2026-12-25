from __future__ import annotations

import json
import uuid
from collections import defaultdict
from typing import List

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.models.db_models import EvalRun, QueryMetric
from app.schemas.api_schemas import (
    AnalyticsOut,
    EvalRunOut,
    EvalRunRequest,
    EvalSample,
    EvalSampleDetail,
    EvalStrategySummary,
    ModeLatencyStat,
)
from app.services.evaluator import load_default_samples, run_evaluation_benchmark

router = APIRouter(prefix="/api", tags=["evaluation"])


def _serialize_eval_run(run: EvalRun) -> EvalRunOut:
    return EvalRunOut(
        id=run.id,
        name=run.name,
        judge_provider=run.judge_provider,
        judge_model=run.judge_model,
        sample_count=run.sample_count,
        strategies=json.loads(run.modes_json) if run.modes_json else [],
        summary=[EvalStrategySummary(**s) for s in json.loads(run.summary_json or "[]")],
        details=[EvalSampleDetail(**d) for d in json.loads(run.details_json or "[]")],
        created_at=run.created_at,
    )


@router.get("/eval/dataset", response_model=List[EvalSample])
def get_default_dataset() -> List[EvalSample]:
    return load_default_samples()


@router.get("/eval/runs", response_model=List[EvalRunOut])
def list_eval_runs(db: Session = Depends(get_db)) -> List[EvalRunOut]:
    runs = db.query(EvalRun).order_by(EvalRun.created_at.desc()).limit(20).all()
    return [_serialize_eval_run(r) for r in runs]


@router.delete("/eval/runs/{run_id}")
def delete_eval_run(run_id: str, db: Session = Depends(get_db)) -> dict:
    run = db.query(EvalRun).filter(EvalRun.id == run_id).first()
    if not run:
        raise HTTPException(status_code=404, detail="Evaluation run not found.")
    db.delete(run)
    db.commit()
    return {"deleted": True, "id": run_id}


@router.post("/eval/run", response_model=EvalRunOut)
def execute_eval_run(payload: EvalRunRequest, db: Session = Depends(get_db)) -> EvalRunOut:
    samples = payload.samples if payload.samples else load_default_samples()
    if not samples:
        raise HTTPException(status_code=400, detail="No evaluation samples provided.")

    judge_provider, judge_model, summaries, details = run_evaluation_benchmark(
        samples=samples,
        strategies=payload.strategies,
        user_role=payload.user_role,
        top_k=payload.top_k,
    )

    run = EvalRun(
        id=uuid.uuid4().hex,
        name=payload.name.strip() or "Ablation Benchmark",
        judge_provider=judge_provider,
        judge_model=judge_model,
        sample_count=len(samples),
        modes_json=json.dumps(payload.strategies),
        summary_json=json.dumps([s.model_dump() for s in summaries]),
        details_json=json.dumps([d.model_dump() for d in details]),
    )
    db.add(run)
    db.commit()
    db.refresh(run)
    return _serialize_eval_run(run)


@router.get("/analytics", response_model=AnalyticsOut)
def get_analytics(db: Session = Depends(get_db)) -> AnalyticsOut:
    rows = db.query(QueryMetric).all()
    if not rows:
        return AnalyticsOut(
            total_queries=0,
            cache_hits=0,
            cache_hit_rate=0.0,
            reranker_usage_rate=0.0,
            avg_retrieval_ms=0.0,
            avg_rerank_ms=0.0,
            avg_ttft_ms=0.0,
            avg_total_ms=0.0,
            by_mode=[],
        )

    total = len(rows)
    cache_hits = sum(1 for r in rows if r.cache_hit)
    rerank_used = sum(1 for r in rows if getattr(r, "used_reranker", False))

    grouped = defaultdict(list)
    for r in rows:
        grouped[r.search_mode].append(r)

    by_mode = [
        ModeLatencyStat(
            search_mode=mode,
            count=len(items),
            avg_retrieval_ms=round(sum(x.retrieval_ms for x in items) / len(items), 1),
            avg_total_ms=round(sum(x.total_ms for x in items) / len(items), 1),
        )
        for mode, items in sorted(grouped.items())
    ]

    return AnalyticsOut(
        total_queries=total,
        cache_hits=cache_hits,
        cache_hit_rate=round(cache_hits / total, 3),
        reranker_usage_rate=round(rerank_used / total, 3),
        avg_retrieval_ms=round(sum(r.retrieval_ms for r in rows) / total, 1),
        avg_rerank_ms=round(sum(getattr(r, "rerank_ms", 0.0) for r in rows) / total, 1),
        avg_ttft_ms=round(sum(r.ttft_ms for r in rows) / total, 1),
        avg_total_ms=round(sum(r.total_ms for r in rows) / total, 1),
        by_mode=by_mode,
    )
