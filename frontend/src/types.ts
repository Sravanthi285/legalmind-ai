export type AccessLevel = 'public' | 'associate' | 'partner' | 'admin';
export type SearchMode = 'hybrid' | 'vector' | 'bm25';
export type EvalStrategy = 'vector' | 'bm25' | 'hybrid' | 'hybrid_rerank';

export interface DocumentItem {
  id: string;
  filename: string;
  source_type: string;
  source_ref: string;
  access_level: AccessLevel;
  page_count: number;
  chunk_count: number;
  ocr_used: boolean;
  file_size_bytes: number;
  status: string;
  error_message: string;
  created_at: string;
}

export interface CitationItem {
  index: number;
  chunk_id: string;
  document_id: string;
  filename: string;
  page_number: number;
  section_title: string;
  access_level: string;
  snippet: string;
  vector_score: number | null;
  bm25_score: number | null;
  rrf_score: number;
  rerank_score: number | null;
}

export interface ResponseMetrics {
  provider: string;
  model: string;
  search_mode: string;
  user_role: string;
  cache_hit: boolean;
  used_reranker?: boolean;
  rewritten_query?: string | null;
  guardrail_blocked?: boolean;
  guardrail_detector?: string | null;
  groundedness_status?: 'grounded' | 'partial' | 'unverified' | 'refused' | string | null;
  groundedness_score?: number | null;
  groundedness_note?: string | null;
  retrieval_ms: number;
  rerank_ms?: number;
  ttft_ms: number;
  total_ms: number;
  retrieved_chunks: number;
}

export interface AuthUser {
  id: string;
  email: string;
  full_name: string;
  role: AccessLevel;
}

export interface ChatMessage {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  citations: CitationItem[];
  metrics?: ResponseMetrics | null;
  rewritten_query?: string | null;
  created_at: string;
  isStreaming?: boolean;
}

export interface ChatSessionSummary {
  id: string;
  title: string;
  created_at: string;
  updated_at: string;
  message_count: number;
}

export interface HealthStatus {
  status: string;
  app: string;
  version: string;
  llm_provider: string;
  llm_configured: boolean;
  available_providers: string[];
  embedding_model: string;
  embedding_mock_mode: boolean;
  qdrant_mode: string;
  vector_count: number;
  document_count: number;
  chunk_count: number;
  cache_backend: string;
  ocr_available: boolean;
  reranker_model?: string;
  auth_required?: boolean;
  prompt_guard_enabled?: boolean;
}

export interface EvalSample {
  question: string;
  ground_truth: string;
  expected_source?: string | null;
}

export interface EvalStrategySummary {
  strategy: string;
  label: string;
  faithfulness: number;
  answer_relevancy: number;
  context_precision: number;
  context_recall: number;
  overall_score: number;
  avg_retrieval_ms: number;
  avg_total_ms: number;
}

export interface EvalSampleDetail {
  strategy: string;
  question: string;
  ground_truth: string;
  answer: string;
  sources: string[];
  faithfulness: number;
  answer_relevancy: number;
  context_precision: number;
  context_recall: number;
  retrieval_ms: number;
  total_ms: number;
}

export interface EvalRun {
  id: string;
  name: string;
  judge_provider: string;
  judge_model: string;
  sample_count: number;
  strategies: string[];
  summary: EvalStrategySummary[];
  details: EvalSampleDetail[];
  created_at: string;
}

export interface ModeLatencyStat {
  search_mode: string;
  count: number;
  avg_retrieval_ms: number;
  avg_total_ms: number;
}

export interface AnalyticsData {
  total_queries: number;
  cache_hits: number;
  cache_hit_rate: number;
  reranker_usage_rate: number;
  avg_retrieval_ms: number;
  avg_rerank_ms: number;
  avg_ttft_ms: number;
  avg_total_ms: number;
  by_mode: ModeLatencyStat[];
}
