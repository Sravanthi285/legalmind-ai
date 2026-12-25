from __future__ import annotations

from datetime import datetime
from typing import List, Literal, Optional

from pydantic import BaseModel, Field

# Hierarchical RBAC levels (lowest -> highest privilege)
AccessLevel = Literal["public", "associate", "partner", "admin"]
SearchMode = Literal["hybrid", "vector", "bm25"]

ROLE_HIERARCHY: dict[str, list[str]] = {
    "public": ["public"],
    "associate": ["public", "associate"],
    "partner": ["public", "associate", "partner"],
    "admin": ["public", "associate", "partner", "admin"],
}


class DocumentOut(BaseModel):
    id: str
    filename: str
    source_type: str
    source_ref: str
    access_level: str
    page_count: int
    chunk_count: int
    ocr_used: bool
    file_size_bytes: int
    status: str
    error_message: str
    created_at: datetime

    model_config = {"from_attributes": True}


class UrlIngestRequest(BaseModel):
    url: str = Field(..., min_length=8, max_length=2048)
    title: Optional[str] = Field(default=None, max_length=256)
    access_level: AccessLevel = "public"


class CitationOut(BaseModel):
    index: int
    chunk_id: str
    document_id: str
    filename: str
    page_number: int
    section_title: str
    access_level: str
    snippet: str
    vector_score: Optional[float] = None
    bm25_score: Optional[float] = None
    rrf_score: float
    rerank_score: Optional[float] = None


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=4000)
    session_id: Optional[str] = None
    user_role: AccessLevel = "admin"
    search_mode: SearchMode = "hybrid"
    top_k: Optional[int] = Field(default=None, ge=1, le=15)
    document_ids: Optional[List[str]] = None
    use_cache: bool = True
    use_reranker: bool = True
    use_query_rewrite: bool = True


class ResponseMetrics(BaseModel):
    provider: str
    model: str
    search_mode: str
    user_role: str
    cache_hit: bool
    used_reranker: bool = False
    rewritten_query: Optional[str] = None
    guardrail_blocked: bool = False
    guardrail_detector: Optional[str] = None
    groundedness_status: Optional[str] = None
    groundedness_score: Optional[float] = None
    groundedness_note: Optional[str] = None
    retrieval_ms: float
    rerank_ms: float = 0.0
    ttft_ms: float
    total_ms: float
    retrieved_chunks: int


class ChatMessageOut(BaseModel):
    id: str
    role: str
    content: str
    citations: List[CitationOut] = Field(default_factory=list)
    metrics: Optional[ResponseMetrics] = None
    created_at: datetime


class ChatSessionOut(BaseModel):
    id: str
    title: str
    created_at: datetime
    updated_at: datetime
    message_count: int = 0


class ChatSessionDetail(BaseModel):
    id: str
    title: str
    created_at: datetime
    updated_at: datetime
    messages: List[ChatMessageOut] = Field(default_factory=list)


class HealthOut(BaseModel):
    status: str
    app: str
    version: str
    llm_provider: str
    llm_configured: bool
    available_providers: List[str]
    embedding_model: str
    embedding_mock_mode: bool
    qdrant_mode: str
    vector_count: int
    document_count: int
    chunk_count: int
    cache_backend: str
    ocr_available: bool
    reranker_model: str = ""
    auth_required: bool = False
    prompt_guard_enabled: bool = True


# --- Phase 3: Auth & RBAC Schemas ---

class RegisterRequest(BaseModel):
    email: str = Field(..., min_length=5, max_length=256)
    password: str = Field(..., min_length=6, max_length=128)
    full_name: str = Field(default="", max_length=128)
    role: AccessLevel = "public"


class LoginRequest(BaseModel):
    email: str = Field(..., min_length=3, max_length=256)
    password: str = Field(..., min_length=1, max_length=128)


class UserOut(BaseModel):
    id: str
    email: str
    full_name: str
    role: AccessLevel

    model_config = {"from_attributes": True}


class AuthTokenOut(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: UserOut


# --- Phase 2: Evaluation & Analytics Schemas ---

EvalStrategy = Literal["vector", "bm25", "hybrid", "hybrid_rerank"]


class EvalSample(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000)
    ground_truth: str = Field(..., min_length=1, max_length=2000)
    expected_source: Optional[str] = None


class EvalRunRequest(BaseModel):
    name: str = Field(default="Ablation Benchmark", max_length=120)
    user_role: AccessLevel = "admin"
    strategies: List[EvalStrategy] = Field(
        default_factory=lambda: ["vector", "bm25", "hybrid", "hybrid_rerank"]
    )
    samples: Optional[List[EvalSample]] = None
    top_k: int = Field(default=4, ge=1, le=10)


class EvalStrategySummary(BaseModel):
    strategy: str
    label: str
    faithfulness: float
    answer_relevancy: float
    context_precision: float
    context_recall: float
    overall_score: float
    avg_retrieval_ms: float
    avg_total_ms: float


class EvalSampleDetail(BaseModel):
    strategy: str
    question: str
    ground_truth: str
    answer: str
    sources: List[str]
    faithfulness: float
    answer_relevancy: float
    context_precision: float
    context_recall: float
    retrieval_ms: float
    total_ms: float


class EvalRunOut(BaseModel):
    id: str
    name: str
    judge_provider: str
    judge_model: str
    sample_count: int
    strategies: List[str]
    summary: List[EvalStrategySummary]
    details: List[EvalSampleDetail]
    created_at: datetime


class ModeLatencyStat(BaseModel):
    search_mode: str
    count: int
    avg_retrieval_ms: float
    avg_total_ms: float


class AnalyticsOut(BaseModel):
    total_queries: int
    cache_hits: int
    cache_hit_rate: float
    reranker_usage_rate: float
    avg_retrieval_ms: float
    avg_rerank_ms: float
    avg_ttft_ms: float
    avg_total_ms: float
    by_mode: List[ModeLatencyStat]
