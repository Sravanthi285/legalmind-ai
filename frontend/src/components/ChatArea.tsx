import React, { useEffect, useRef, useState } from 'react';
import {
  BookOpen,
  Cpu,
  Database,
  GitBranch,
  Loader2,
  Send,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  Zap,
} from 'lucide-react';
import type {
  AccessLevel,
  AuthUser,
  ChatMessage,
  CitationItem,
  HealthStatus,
  SearchMode,
} from '../types';

interface ChatAreaProps {
  messages: ChatMessage[];
  health: HealthStatus | null;
  isStreaming: boolean;
  userRole: AccessLevel;
  currentUser: AuthUser | null;
  searchMode: SearchMode;
  useReranker: boolean;
  onChangeRole: (role: AccessLevel) => void;
  onChangeSearchMode: (mode: SearchMode) => void;
  onToggleReranker: (enabled: boolean) => void;
  onSend: (query: string) => void;
  onInspectCitation: (citations: CitationItem[], activeIndex?: number) => void;
}

const STARTER_PROMPTS = [
  'What are the termination notice obligations across these documents?',
  'Summarize the confidentiality and data retention clauses.',
  'Are there any payment deadlines or penalty fees mentioned?',
];

export const ChatArea: React.FC<ChatAreaProps> = ({
  messages,
  health,
  isStreaming,
  userRole,
  currentUser,
  searchMode,
  useReranker,
  onChangeRole,
  onChangeSearchMode,
  onToggleReranker,
  onSend,
  onInspectCitation,
}) => {
  const [input, setInput] = useState('');
  const bottomRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages]);

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    const trimmed = input.trim();
    if (!trimmed || isStreaming) return;
    setInput('');
    onSend(trimmed);
  };

  /** Render inline markdown (**bold**, `code`) and clickable [1] citation pills without extra deps. */
  const renderInline = (text: string, citations: CitationItem[], keyPrefix: string) => {
    // Some open-weight LLMs occasionally emit fullwidth brackets like 【1】 — normalize to [1]
    const normalized = text.replace(/【(\d+)】/g, '[$1]');
    const tokens = normalized.split(/(\[\d+\]|\*\*[^*]+\*\*|`[^`]+`)/g);
    return tokens.map((token, i) => {
      const citeMatch = token.match(/^\[(\d+)\]$/);
      if (citeMatch) {
        const idx = Number(citeMatch[1]);
        if (citations.some((c) => c.index === idx)) {
          return (
            <button
              key={`${keyPrefix}-${i}`}
              onClick={() => onInspectCitation(citations, idx)}
              className="mx-0.5 inline-flex items-center rounded bg-indigo-100 px-1.5 py-0.5 text-[11px] font-semibold text-indigo-700 transition hover:bg-indigo-600 hover:text-white"
              title={`Inspect source [${idx}]`}
            >
              {idx}
            </button>
          );
        }
      }
      if (token.startsWith('**') && token.endsWith('**') && token.length > 4) {
        return (
          <strong key={`${keyPrefix}-${i}`} className="font-semibold text-slate-900">
            {token.slice(2, -2)}
          </strong>
        );
      }
      if (token.startsWith('`') && token.endsWith('`') && token.length > 2) {
        return (
          <code
            key={`${keyPrefix}-${i}`}
            className="rounded bg-slate-100 px-1 py-0.5 font-mono text-[12px] text-slate-800"
          >
            {token.slice(1, -1)}
          </code>
        );
      }
      return <React.Fragment key={`${keyPrefix}-${i}`}>{token}</React.Fragment>;
    });
  };

  /** Render plain/markdown answer text cleanly with bold, bullets, and clickable [1] badges. */
  const renderContent = (content: string, citations: CitationItem[]) => {
    return content.split('\n').map((line, lineIdx) => {
      const trimmed = line.trim();
      if (!trimmed) return <div key={lineIdx} className="h-2" />;
      if (/^[-*]\s+/.test(trimmed)) {
        return (
          <div key={lineIdx} className="flex gap-2 pl-1">
            <span className="mt-2 h-1.5 w-1.5 shrink-0 rounded-full bg-indigo-500" />
            <span>{renderInline(trimmed.replace(/^[-*]\s+/, ''), citations, `l${lineIdx}`)}</span>
          </div>
        );
      }
      return <p key={lineIdx}>{renderInline(line, citations, `l${lineIdx}`)}</p>;
    });
  };

  return (
    <main className="flex h-full min-w-0 flex-1 flex-col bg-slate-50">
      {/* Top Toolbar */}
      <header className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-200 bg-white px-5 py-3">
        <div className="flex flex-wrap items-center gap-2 text-xs">
          <span
            className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 font-medium ${
              health?.llm_configured
                ? 'border-emerald-200 bg-emerald-50 text-emerald-700'
                : 'border-amber-200 bg-amber-50 text-amber-700'
            }`}
          >
            <span
              className={`h-2 w-2 rounded-full ${
                health?.llm_configured ? 'bg-emerald-500' : 'bg-amber-500'
              }`}
            />
            {health?.llm_configured
              ? `LLM: ${health.available_providers.join(' → ')}`
              : 'Retrieval Preview (Add API key in .env)'}
          </span>
          {health && (
            <span className="inline-flex items-center gap-1 rounded-full border border-slate-200 bg-slate-50 px-2.5 py-1 text-slate-600">
              <Database className="h-3 w-3 text-indigo-500" />
              Qdrant {health.qdrant_mode} · {health.vector_count} vectors
            </span>
          )}
        </div>

        {/* Interactive Demo Controls: Retrieval Mode + RBAC Role */}
        <div className="flex flex-wrap items-center gap-2 text-xs">
          <label className="flex shrink-0 items-center gap-1.5 whitespace-nowrap rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1.5 text-slate-600">
            <Sparkles className="h-3.5 w-3.5 shrink-0 text-indigo-500" />
            <span className="font-medium">Search:</span>
            <select
              value={searchMode}
              onChange={(e) => onChangeSearchMode(e.target.value as SearchMode)}
              className="bg-transparent font-semibold text-slate-900 outline-none"
            >
              <option value="hybrid">Hybrid (RRF)</option>
              <option value="vector">Vector Only</option>
              <option value="bm25">BM25 Only</option>
            </select>
          </label>

          <button
            type="button"
            onClick={() => onToggleReranker(!useReranker)}
            title="Toggle ONNX cross-encoder reranker (ms-marco-MiniLM-L-6-v2)"
            className={`inline-flex shrink-0 items-center gap-1 whitespace-nowrap rounded-lg border px-2.5 py-1.5 font-semibold transition ${
              useReranker
                ? 'border-violet-300 bg-violet-50 text-violet-700'
                : 'border-slate-200 bg-slate-50 text-slate-500 hover:bg-slate-100'
            }`}
          >
            <GitBranch className="h-3.5 w-3.5" />
            Rerank: {useReranker ? 'ON' : 'OFF'}
          </button>

          <label
            className={`flex shrink-0 items-center gap-1.5 whitespace-nowrap rounded-lg border px-2.5 py-1.5 ${
              currentUser
                ? 'border-emerald-200 bg-emerald-50 text-emerald-700'
                : 'border-slate-200 bg-slate-50 text-slate-600'
            }`}
            title={
              currentUser
                ? 'Role locked to your verified server-side JWT token'
                : 'Preview role selector (sign in for enforced JWT RBAC)'
            }
          >
            <ShieldCheck className="h-3.5 w-3.5 text-emerald-600" />
            <span className="font-medium">{currentUser ? 'JWT:' : 'Role:'}</span>
            {currentUser ? (
              <span className="font-semibold uppercase text-emerald-800">{currentUser.role}</span>
            ) : (
              <select
                value={userRole}
                onChange={(e) => onChangeRole(e.target.value as AccessLevel)}
                className="bg-transparent font-semibold text-slate-900 outline-none"
              >
                <option value="public">Public</option>
                <option value="associate">Associate</option>
                <option value="partner">Partner</option>
                <option value="admin">Admin</option>
              </select>
            )}
          </label>
        </div>
      </header>

      {/* Messages Feed */}
      <div className="flex-1 overflow-y-auto px-4 py-6 sm:px-8">
        <div className="mx-auto max-w-3xl space-y-6">
          {messages.length === 0 ? (
            <div className="py-16 text-center">
              <div className="mx-auto mb-4 flex h-14 w-14 items-center justify-center rounded-2xl bg-indigo-600/10 text-indigo-600">
                <BookOpen className="h-7 w-7" />
              </div>
              <h2 className="text-xl font-semibold text-slate-900">
                Ask anything about your documents
              </h2>
              <p className="mx-auto mt-2 max-w-md text-sm text-slate-500">
                Powered by hybrid search (BM25 + Qdrant vectors with Reciprocal Rank Fusion),
                role-based filtering, and verifiable page-level citations.
              </p>
              <div className="mt-8 grid gap-2.5 sm:grid-cols-3">
                {STARTER_PROMPTS.map((prompt) => (
                  <button
                    key={prompt}
                    onClick={() => onSend(prompt)}
                    className="rounded-xl border border-slate-200 bg-white p-3.5 text-left text-xs leading-relaxed text-slate-700 shadow-sm transition hover:border-indigo-400 hover:shadow-md"
                  >
                    {prompt}
                  </button>
                ))}
              </div>
            </div>
          ) : (
            messages.map((msg) => (
              <div
                key={msg.id}
                className={`flex ${msg.role === 'user' ? 'justify-end' : 'justify-start'}`}
              >
                {msg.role === 'user' ? (
                  <div className="max-w-[82%] rounded-2xl rounded-br-md bg-slate-900 px-4 py-3 text-sm text-white shadow-sm">
                    {msg.content}
                  </div>
                ) : (
                  <div className="w-full space-y-2.5 rounded-2xl border border-slate-200 bg-white p-4 shadow-sm">
                    {(msg.rewritten_query || msg.metrics?.rewritten_query) && (
                      <div className="inline-flex max-w-full items-center gap-1.5 rounded-lg bg-sky-50 px-2.5 py-1 text-[11px] text-sky-700">
                        <Sparkles className="h-3 w-3 shrink-0" />
                        <span className="truncate">
                          Rewritten query:{' '}
                          <strong>{msg.rewritten_query || msg.metrics?.rewritten_query}</strong>
                        </span>
                      </div>
                    )}
                    <div className="space-y-1 text-sm leading-relaxed text-slate-800">
                      {msg.content ? (
                        renderContent(msg.content, msg.citations)
                      ) : msg.isStreaming ? (
                        <span className="inline-flex items-center gap-2 text-slate-400">
                          <Loader2 className="h-4 w-4 animate-spin text-indigo-500" />
                          Searching knowledge base…
                        </span>
                      ) : null}
                      {msg.isStreaming && msg.content && (
                        <span className="ml-1 inline-block h-4 w-1.5 animate-pulse rounded-sm bg-indigo-500 align-middle" />
                      )}
                    </div>

                    {/* Citations Bar */}
                    {msg.citations.length > 0 && (
                      <div className="flex flex-wrap items-center gap-1.5 border-t border-slate-100 pt-2.5">
                        <span className="mr-1 text-[11px] font-medium text-slate-500">Sources:</span>
                        {msg.citations.map((c) => (
                          <button
                            key={c.chunk_id}
                            onClick={() => onInspectCitation(msg.citations, c.index)}
                            className="inline-flex max-w-[220px] items-center gap-1 truncate rounded-full border border-slate-200 bg-slate-50 px-2.5 py-1 text-[11px] text-slate-700 transition hover:border-indigo-400 hover:bg-indigo-50 hover:text-indigo-700"
                          >
                            <span className="font-semibold text-indigo-600">[{c.index}]</span>
                            <span className="truncate">{c.filename}</span>
                            <span className="shrink-0 text-slate-400">p.{c.page_number}</span>
                          </button>
                        ))}
                      </div>
                    )}

                    {/* LLMOps Telemetry Strip */}
                    {msg.metrics && (
                      <div className="flex flex-wrap items-center gap-2 pt-0.5 text-[10px] text-slate-500">
                        <span className="inline-flex items-center gap-1 rounded bg-slate-100 px-1.5 py-0.5 font-medium">
                          <Cpu className="h-3 w-3" />
                          {msg.metrics.provider} · {msg.metrics.model}
                        </span>
                        <span>retrieval {msg.metrics.retrieval_ms}ms</span>
                        {msg.metrics.used_reranker && (
                          <span className="text-violet-600">
                            rerank {msg.metrics.rerank_ms ?? 0}ms
                          </span>
                        )}
                        <span>TTFT {msg.metrics.ttft_ms}ms</span>
                        <span>total {msg.metrics.total_ms}ms</span>
                        <span className="uppercase">{msg.metrics.search_mode}</span>
                        {msg.metrics.cache_hit && (
                          <span className="inline-flex items-center gap-0.5 rounded bg-emerald-100 px-1.5 py-0.5 font-semibold text-emerald-700">
                            <Zap className="h-2.5 w-2.5" /> CACHE HIT
                          </span>
                        )}
                        {msg.metrics.guardrail_blocked && (
                          <span className="inline-flex items-center gap-0.5 rounded bg-rose-100 px-1.5 py-0.5 font-semibold text-rose-700">
                            <ShieldAlert className="h-2.5 w-2.5" /> PROMPT GUARD BLOCKED
                          </span>
                        )}
                        {!msg.metrics.guardrail_blocked && msg.metrics.groundedness_status && (
                          <span
                            title={msg.metrics.groundedness_note || ''}
                            className={`inline-flex items-center gap-0.5 rounded px-1.5 py-0.5 font-semibold ${
                              msg.metrics.groundedness_status === 'grounded'
                                ? 'bg-emerald-50 text-emerald-700'
                                : msg.metrics.groundedness_status === 'refused'
                                ? 'bg-slate-100 text-slate-600'
                                : msg.metrics.groundedness_status === 'partial'
                                ? 'bg-amber-50 text-amber-700'
                                : 'bg-rose-50 text-rose-700'
                            }`}
                          >
                            <ShieldCheck className="h-2.5 w-2.5" />
                            {msg.metrics.groundedness_status.toUpperCase()}
                            {msg.metrics.groundedness_score !== null &&
                              msg.metrics.groundedness_score !== undefined &&
                              msg.metrics.groundedness_status !== 'refused' &&
                              ` ${Math.round(msg.metrics.groundedness_score * 100)}%`}
                          </span>
                        )}
                      </div>
                    )}
                  </div>
                )}
              </div>
            ))
          )}
          <div ref={bottomRef} />
        </div>
      </div>

      {/* Composer */}
      <div className="border-t border-slate-200 bg-white px-4 py-3 sm:px-8">
        <form onSubmit={handleSubmit} className="mx-auto flex min-w-0 max-w-3xl items-center gap-2.5">
          <input
            type="text"
            value={input}
            onChange={(e) => setInput(e.target.value)}
            placeholder="Ask a question across your uploaded documents…"
            disabled={isStreaming}
            className="min-w-0 flex-1 rounded-xl border border-slate-300 bg-slate-50 px-4 py-3 text-sm text-slate-900 placeholder-slate-400 outline-none transition focus:border-indigo-500 focus:bg-white focus:ring-2 focus:ring-indigo-100 disabled:opacity-60"
          />
          <button
            type="submit"
            disabled={!input.trim() || isStreaming}
            className="inline-flex h-11 shrink-0 items-center gap-1.5 rounded-xl bg-indigo-600 px-4 text-sm font-medium text-white shadow-sm transition hover:bg-indigo-700 disabled:cursor-not-allowed disabled:opacity-50"
          >
            {isStreaming ? (
              <Loader2 className="h-4 w-4 animate-spin" />
            ) : (
              <Send className="h-4 w-4" />
            )}
            Ask
          </button>
        </form>
        <p className="mx-auto mt-1.5 max-w-3xl text-center text-[11px] text-slate-400">
          Answers are strictly grounded in authorized documents for the active role (<strong>{userRole}</strong>). Always verify critical legal decisions against source PDFs.
        </p>
      </div>
    </main>
  );
};
