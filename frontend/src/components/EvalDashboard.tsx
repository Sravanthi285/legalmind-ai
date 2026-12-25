import React, { useCallback, useEffect, useMemo, useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import {
  Activity,
  Award,
  Clock,
  Layers,
  Loader2,
  Play,
  RefreshCw,
  Trash2,
  Zap,
} from 'lucide-react';
import {
  deleteEvalRun,
  fetchAnalytics,
  fetchEvalDataset,
  fetchEvalRuns,
  runEvaluation,
} from '../api';
import type { AccessLevel, AnalyticsData, EvalRun, EvalStrategy } from '../types';

interface EvalDashboardProps {
  userRole: AccessLevel;
  onNotify: (type: 'ok' | 'err', text: string) => void;
}

const ALL_STRATEGIES: { id: EvalStrategy; label: string }[] = [
  { id: 'vector', label: 'Vector Only' },
  { id: 'bm25', label: 'BM25 Only' },
  { id: 'hybrid', label: 'Hybrid (RRF)' },
  { id: 'hybrid_rerank', label: 'Hybrid + Rerank' },
];

export const EvalDashboard: React.FC<EvalDashboardProps> = ({ userRole, onNotify }) => {
  const [analytics, setAnalytics] = useState<AnalyticsData | null>(null);
  const [runs, setRuns] = useState<EvalRun[]>([]);
  const [activeRunId, setActiveRunId] = useState<string | null>(null);
  const [datasetText, setDatasetText] = useState('[]');
  const [runName, setRunName] = useState('NDA Ablation Benchmark');
  const [selectedStrategies, setSelectedStrategies] = useState<EvalStrategy[]>([
    'vector',
    'bm25',
    'hybrid',
    'hybrid_rerank',
  ]);
  const [running, setRunning] = useState(false);
  const [showEditor, setShowEditor] = useState(false);

  const loadData = useCallback(async () => {
    try {
      const [a, r, ds] = await Promise.all([
        fetchAnalytics(),
        fetchEvalRuns(),
        fetchEvalDataset(),
      ]);
      setAnalytics(a);
      setRuns(r);
      setActiveRunId((cur) => cur || r[0]?.id || null);
      setDatasetText((prev) => (prev === '[]' ? JSON.stringify(ds, null, 2) : prev));
    } catch (err) {
      onNotify('err', err instanceof Error ? err.message : 'Failed to load evaluation data.');
    }
  }, [onNotify]);

  useEffect(() => {
    loadData();
  }, [loadData]);

  const activeRun = useMemo(
    () => runs.find((r) => r.id === activeRunId) || runs[0] || null,
    [runs, activeRunId]
  );

  const bestStrategy = useMemo(() => {
    if (!activeRun || activeRun.summary.length === 0) return null;
    return [...activeRun.summary].sort((a, b) => b.overall_score - a.overall_score)[0];
  }, [activeRun]);

  const chartData = useMemo(() => {
    if (!activeRun) return [];
    return activeRun.summary.map((s) => ({
      name: s.label,
      Faithfulness: Math.round(s.faithfulness * 100),
      Relevancy: Math.round(s.answer_relevancy * 100),
      'Ctx Precision': Math.round(s.context_precision * 100),
      'Ctx Recall': Math.round(s.context_recall * 100),
    }));
  }, [activeRun]);

  const toggleStrategy = (id: EvalStrategy) => {
    setSelectedStrategies((prev) =>
      prev.includes(id) ? (prev.length > 1 ? prev.filter((x) => x !== id) : prev) : [...prev, id]
    );
  };

  const handleRunEval = async () => {
    let parsedSamples;
    try {
      parsedSamples = JSON.parse(datasetText);
      if (!Array.isArray(parsedSamples) || parsedSamples.length === 0) {
        throw new Error('Dataset must be a non-empty JSON array.');
      }
    } catch (err) {
      onNotify('err', err instanceof Error ? err.message : 'Invalid dataset JSON.');
      return;
    }

    setRunning(true);
    try {
      const result = await runEvaluation({
        name: runName.trim() || 'Ablation Benchmark',
        user_role: userRole,
        strategies: selectedStrategies,
        samples: parsedSamples,
        top_k: 4,
      });
      setRuns((prev) => [result, ...prev]);
      setActiveRunId(result.id);
      onNotify('ok', `Evaluation complete (judge: ${result.judge_provider}).`);
    } catch (err) {
      onNotify('err', err instanceof Error ? err.message : 'Evaluation failed.');
    } finally {
      setRunning(false);
    }
  };

  const handleDeleteRun = async (id: string) => {
    try {
      await deleteEvalRun(id);
      const next = runs.filter((r) => r.id !== id);
      setRuns(next);
      if (activeRunId === id) setActiveRunId(next[0]?.id || null);
      onNotify('ok', 'Evaluation run deleted.');
    } catch (err) {
      onNotify('err', err instanceof Error ? err.message : 'Failed to delete run.');
    }
  };

  return (
    <main className="flex h-full min-w-0 flex-1 flex-col overflow-y-auto bg-slate-50 px-6 py-6">
      <div className="mx-auto w-full max-w-6xl space-y-6">
        {/* Header */}
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-xl font-semibold text-slate-900">
              Evaluation &amp; LLMOps Dashboard
            </h2>
            <p className="text-sm text-slate-500">
              Compare Vector, BM25, Hybrid (RRF), and Hybrid + Cross-Encoder Reranking with RAGAS-style metrics.
            </p>
          </div>
          <button
            onClick={loadData}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs font-medium text-slate-700 shadow-sm transition hover:bg-slate-50"
          >
            <RefreshCw className="h-3.5 w-3.5" />
            Refresh
          </button>
        </div>

        {/* Live Telemetry KPI Cards */}
        <div className="grid grid-cols-2 gap-4 lg:grid-cols-4">
          <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm">
            <div className="flex items-center justify-between text-xs text-slate-500">
              <span>Total Queries</span>
              <Activity className="h-4 w-4 text-indigo-500" />
            </div>
            <p className="mt-2 text-2xl font-bold text-slate-900">
              {analytics?.total_queries ?? 0}
            </p>
            <p className="mt-1 text-[11px] text-slate-400">
              Avg total {analytics?.avg_total_ms ?? 0} ms
            </p>
          </div>

          <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm">
            <div className="flex items-center justify-between text-xs text-slate-500">
              <span>Cache Hit Rate</span>
              <Zap className="h-4 w-4 text-emerald-500" />
            </div>
            <p className="mt-2 text-2xl font-bold text-slate-900">
              {Math.round((analytics?.cache_hit_rate ?? 0) * 100)}%
            </p>
            <p className="mt-1 text-[11px] text-slate-400">
              {analytics?.cache_hits ?? 0} cached responses
            </p>
          </div>

          <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm">
            <div className="flex items-center justify-between text-xs text-slate-500">
              <span>Avg Retrieval / Rerank</span>
              <Clock className="h-4 w-4 text-sky-500" />
            </div>
            <p className="mt-2 text-2xl font-bold text-slate-900">
              {analytics?.avg_retrieval_ms ?? 0}
              <span className="ml-1 text-sm font-medium text-slate-400">ms</span>
            </p>
            <p className="mt-1 text-[11px] text-slate-400">
              Rerank avg {analytics?.avg_rerank_ms ?? 0} ms
            </p>
          </div>

          <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm">
            <div className="flex items-center justify-between text-xs text-slate-500">
              <span>Best Strategy</span>
              <Award className="h-4 w-4 text-amber-500" />
            </div>
            <p className="mt-2 truncate text-lg font-bold text-slate-900">
              {bestStrategy ? bestStrategy.label : 'Run eval'}
            </p>
            <p className="mt-1 text-[11px] text-slate-400">
              {bestStrategy
                ? `Overall ${Math.round(bestStrategy.overall_score * 100)}%`
                : 'No benchmark runs yet'}
            </p>
          </div>
        </div>

        {/* Benchmark Runner Card */}
        <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex flex-wrap items-center gap-2">
              <input
                type="text"
                value={runName}
                onChange={(e) => setRunName(e.target.value)}
                placeholder="Benchmark name"
                className="rounded-lg border border-slate-300 bg-slate-50 px-3 py-2 text-xs font-medium text-slate-900 outline-none focus:border-indigo-500 focus:bg-white"
              />
              {ALL_STRATEGIES.map((st) => {
                const active = selectedStrategies.includes(st.id);
                return (
                  <button
                    key={st.id}
                    onClick={() => toggleStrategy(st.id)}
                    className={`rounded-full border px-3 py-1.5 text-[11px] font-medium transition ${
                      active
                        ? 'border-indigo-500 bg-indigo-50 text-indigo-700'
                        : 'border-slate-200 bg-white text-slate-500 hover:bg-slate-50'
                    }`}
                  >
                    {st.label}
                  </button>
                );
              })}
            </div>

            <div className="flex items-center gap-2">
              <button
                onClick={() => setShowEditor((v) => !v)}
                className="rounded-lg border border-slate-200 px-3 py-2 text-xs font-medium text-slate-600 transition hover:bg-slate-50"
              >
                {showEditor ? 'Hide Dataset JSON' : 'Edit Golden Dataset'}
              </button>
              <button
                onClick={handleRunEval}
                disabled={running}
                className="inline-flex items-center gap-1.5 rounded-xl bg-indigo-600 px-4 py-2 text-xs font-semibold text-white shadow-sm transition hover:bg-indigo-700 disabled:opacity-60"
              >
                {running ? (
                  <>
                    <Loader2 className="h-3.5 w-3.5 animate-spin" />
                    Running benchmark…
                  </>
                ) : (
                  <>
                    <Play className="h-3.5 w-3.5" />
                    Run Evaluation
                  </>
                )}
              </button>
            </div>
          </div>

          {showEditor && (
            <textarea
              value={datasetText}
              onChange={(e) => setDatasetText(e.target.value)}
              rows={9}
              className="mt-4 w-full rounded-xl border border-slate-200 bg-slate-950 p-3 font-mono text-xs text-slate-100 outline-none focus:border-indigo-500"
            />
          )}

          <p className="mt-3 text-[11px] text-slate-400">
            Uses your active role (<strong>{userRole}</strong>) and automatically prefers <strong>Gemini</strong> as the LLM-as-judge when configured. Make sure <code>sample_nda.md</code> is uploaded before running the starter NDA dataset.
          </p>
        </div>

        {/* Results Chart + Summary Table */}
        {activeRun ? (
          <>
            <div className="grid gap-6 lg:grid-cols-3">
              <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm lg:col-span-2">
                <div className="mb-4 flex items-center justify-between">
                  <div>
                    <h3 className="text-sm font-semibold text-slate-900">
                      RAGAS-Style Score Comparison (%)
                    </h3>
                    <p className="text-[11px] text-slate-500">
                      {activeRun.name} · {activeRun.sample_count} questions · Judge:{' '}
                      {activeRun.judge_provider} ({activeRun.judge_model})
                    </p>
                  </div>
                </div>
                <div className="h-72 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={chartData} margin={{ top: 8, right: 12, left: -12, bottom: 0 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                      <XAxis dataKey="name" tick={{ fontSize: 11 }} />
                      <YAxis domain={[0, 100]} tick={{ fontSize: 11 }} />
                      <Tooltip />
                      <Legend wrapperStyle={{ fontSize: 11 }} />
                      <Bar dataKey="Faithfulness" fill="#4f46e5" radius={[4, 4, 0, 0]} />
                      <Bar dataKey="Relevancy" fill="#0ea5e9" radius={[4, 4, 0, 0]} />
                      <Bar dataKey="Ctx Precision" fill="#10b981" radius={[4, 4, 0, 0]} />
                      <Bar dataKey="Ctx Recall" fill="#f59e0b" radius={[4, 4, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>

              {/* Saved Runs Sidebar */}
              <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
                <h3 className="mb-3 flex items-center gap-1.5 text-sm font-semibold text-slate-900">
                  <Layers className="h-4 w-4 text-indigo-500" />
                  Saved Benchmark Runs ({runs.length})
                </h3>
                <div className="max-h-72 space-y-2 overflow-y-auto">
                  {runs.map((run) => (
                    <div
                      key={run.id}
                      onClick={() => setActiveRunId(run.id)}
                      className={`group flex cursor-pointer items-center justify-between rounded-xl border p-3 text-xs transition ${
                        activeRun.id === run.id
                          ? 'border-indigo-500 bg-indigo-50/50'
                          : 'border-slate-200 hover:border-slate-300'
                      }`}
                    >
                      <div className="min-w-0">
                        <p className="truncate font-semibold text-slate-900">{run.name}</p>
                        <p className="mt-0.5 text-[10px] text-slate-500">
                          {run.sample_count} Qs · {run.strategies.length} modes · {run.judge_provider}
                        </p>
                      </div>
                      <button
                        onClick={(e) => {
                          e.stopPropagation();
                          handleDeleteRun(run.id);
                        }}
                        className="rounded p-1 text-slate-400 opacity-0 transition hover:bg-slate-100 hover:text-rose-500 group-hover:opacity-100"
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                      </button>
                    </div>
                  ))}
                </div>
              </div>
            </div>

            {/* Strategy Comparison Table */}
            <div className="overflow-hidden rounded-2xl border border-slate-200 bg-white shadow-sm">
              <div className="border-b border-slate-200 px-5 py-3.5">
                <h3 className="text-sm font-semibold text-slate-900">
                  Ablation Summary Table (Copy into your README!)
                </h3>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead className="bg-slate-50 text-[11px] uppercase text-slate-500">
                    <tr>
                      <th className="px-4 py-3">Strategy</th>
                      <th className="px-4 py-3">Faithfulness</th>
                      <th className="px-4 py-3">Answer Relevancy</th>
                      <th className="px-4 py-3">Context Precision</th>
                      <th className="px-4 py-3">Context Recall</th>
                      <th className="px-4 py-3">Overall</th>
                      <th className="px-4 py-3">Avg Retrieval</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {activeRun.summary.map((s) => (
                      <tr key={s.strategy} className="hover:bg-slate-50/70">
                        <td className="px-4 py-3 font-semibold text-slate-900">{s.label}</td>
                        <td className="px-4 py-3">{Math.round(s.faithfulness * 100)}%</td>
                        <td className="px-4 py-3">{Math.round(s.answer_relevancy * 100)}%</td>
                        <td className="px-4 py-3">{Math.round(s.context_precision * 100)}%</td>
                        <td className="px-4 py-3">{Math.round(s.context_recall * 100)}%</td>
                        <td className="px-4 py-3">
                          <span className="rounded-full bg-indigo-50 px-2 py-0.5 font-semibold text-indigo-700">
                            {Math.round(s.overall_score * 100)}%
                          </span>
                        </td>
                        <td className="px-4 py-3 text-slate-500">{s.avg_retrieval_ms} ms</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            {/* Per-Question Breakdown */}
            <div className="overflow-hidden rounded-2xl border border-slate-200 bg-white shadow-sm">
              <div className="border-b border-slate-200 px-5 py-3.5">
                <h3 className="text-sm font-semibold text-slate-900">
                  Per-Question Evaluation Details
                </h3>
              </div>
              <div className="max-h-96 overflow-y-auto">
                <table className="w-full text-left text-xs">
                  <thead className="sticky top-0 bg-slate-50 text-[11px] uppercase text-slate-500">
                    <tr>
                      <th className="px-4 py-2.5">Mode</th>
                      <th className="px-4 py-2.5">Question</th>
                      <th className="px-4 py-2.5">F / R / P / C</th>
                      <th className="px-4 py-2.5">Sources</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {activeRun.details.map((d, idx) => (
                      <tr key={idx} className="align-top hover:bg-slate-50/70">
                        <td className="whitespace-nowrap px-4 py-3 font-medium text-indigo-700">
                          {d.strategy}
                        </td>
                        <td className="px-4 py-3">
                          <p className="font-medium text-slate-900">{d.question}</p>
                          <p className="mt-1 line-clamp-2 text-[11px] text-slate-500">
                            {d.answer}
                          </p>
                        </td>
                        <td className="whitespace-nowrap px-4 py-3 font-mono text-[11px] text-slate-700">
                          {d.faithfulness.toFixed(2)} / {d.answer_relevancy.toFixed(2)} /{' '}
                          {d.context_precision.toFixed(2)} / {d.context_recall.toFixed(2)}
                        </td>
                        <td className="px-4 py-3 text-[11px] text-slate-500">
                          {d.sources.slice(0, 2).join(', ') || '—'}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </>
        ) : (
          <div className="rounded-2xl border border-dashed border-slate-300 bg-white p-12 text-center">
            <Layers className="mx-auto h-10 w-10 text-slate-300" />
            <h3 className="mt-3 text-sm font-semibold text-slate-900">No benchmark runs yet</h3>
            <p className="mx-auto mt-1 max-w-md text-xs text-slate-500">
              Click <strong>Run Evaluation</strong> above to compare Vector Only, BM25 Only, Hybrid (RRF), and Hybrid + Cross-Encoder Reranking on your golden dataset.
            </p>
          </div>
        )}
      </div>
    </main>
  );
};
