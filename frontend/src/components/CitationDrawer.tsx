import React from 'react';
import { FileText, Shield, X } from 'lucide-react';
import type { CitationItem } from '../types';

interface CitationDrawerProps {
  citations: CitationItem[];
  activeIndex: number | null;
  onClose: () => void;
  onSelectIndex: (index: number) => void;
}

export const CitationDrawer: React.FC<CitationDrawerProps> = ({
  citations,
  activeIndex,
  onClose,
  onSelectIndex,
}) => {
  if (citations.length === 0) return null;

  return (
    <aside className="fixed inset-y-0 right-0 z-40 flex h-full w-full max-w-sm shrink-0 flex-col border-l border-slate-200 bg-white shadow-2xl xl:static xl:z-auto xl:w-96 xl:shadow-none">
      <div className="flex items-center justify-between border-b border-slate-200 px-4 py-3.5">
        <div>
          <h3 className="text-sm font-semibold text-slate-900">Source Evidence</h3>
          <p className="text-[11px] text-slate-500">
            Ranked by Reciprocal Rank Fusion (BM25 + Vector)
          </p>
        </div>
        <button
          onClick={onClose}
          className="rounded-lg p-1.5 text-slate-400 transition hover:bg-slate-100 hover:text-slate-700"
          aria-label="Close citations drawer"
        >
          <X className="h-4 w-4" />
        </button>
      </div>

      <div className="flex-1 space-y-3 overflow-y-auto p-4">
        {citations.map((c) => {
          const isActive = activeIndex === c.index;
          return (
            <div
              key={c.chunk_id}
              onClick={() => onSelectIndex(c.index)}
              className={`cursor-pointer rounded-xl border p-3.5 transition ${
                isActive
                  ? 'border-indigo-500 bg-indigo-50/40 ring-1 ring-indigo-200'
                  : 'border-slate-200 bg-white hover:border-slate-300'
              }`}
            >
              <div className="flex items-start justify-between gap-2">
                <div className="flex min-w-0 items-center gap-2">
                  <span className="flex h-6 w-6 shrink-0 items-center justify-center rounded-md bg-indigo-600 text-xs font-semibold text-white">
                    {c.index}
                  </span>
                  <div className="min-w-0">
                    <p className="flex items-center gap-1 truncate text-xs font-semibold text-slate-900">
                      <FileText className="h-3.5 w-3.5 shrink-0 text-indigo-500" />
                      <span className="truncate">{c.filename}</span>
                    </p>
                    <p className="text-[11px] text-slate-500">
                      Page {c.page_number}
                      {c.section_title ? ` · ${c.section_title}` : ''}
                    </p>
                  </div>
                </div>
                <span className="inline-flex shrink-0 items-center gap-0.5 rounded-full bg-slate-100 px-2 py-0.5 text-[10px] font-medium uppercase text-slate-600">
                  <Shield className="h-2.5 w-2.5" />
                  {c.access_level}
                </span>
              </div>

              <p className="mt-2.5 rounded-lg bg-slate-50 p-2.5 text-xs leading-relaxed text-slate-700">
                “{c.snippet.replace(/\*\*/g, '')}”
              </p>

              <div className="mt-2.5 flex flex-wrap gap-1.5 text-[10px] font-medium">
                {c.rerank_score !== null && c.rerank_score !== undefined && (
                  <span className="rounded bg-violet-50 px-2 py-0.5 font-semibold text-violet-700">
                    Rerank: {(c.rerank_score * 100).toFixed(1)}%
                  </span>
                )}
                <span className="rounded bg-indigo-50 px-2 py-0.5 text-indigo-700">
                  RRF: {c.rrf_score.toFixed(4)}
                </span>
                {c.vector_score !== null && (
                  <span className="rounded bg-sky-50 px-2 py-0.5 text-sky-700">
                    Vector: {c.vector_score.toFixed(3)}
                  </span>
                )}
                {c.bm25_score !== null && (
                  <span className="rounded bg-amber-50 px-2 py-0.5 text-amber-700">
                    BM25: {c.bm25_score.toFixed(2)}
                  </span>
                )}
              </div>
            </div>
          );
        })}
      </div>
    </aside>
  );
};
