import React, { useEffect, useState } from 'react';
import {
  Activity,
  BarChart3,
  Bot,
  CheckCircle2,
  Cpu,
  Database,
  FileText,
  FlaskConical,
  Send,
  ShieldCheck,
  Sparkles,
  Upload,
} from 'lucide-react';

interface DocumentInfo {
  doc_id: string;
  filename: string;
  doc_type: 'document' | 'dataset';
  chunk_count: number;
  row_count: number;
  columns: string[];
}

interface AgentStep {
  agent: string;
  status: 'completed' | 'retried' | 'skipped';
  summary: string;
  duration_ms: number;
}

interface Citation {
  chunk_id: string;
  source: string;
  score: number;
  snippet: string;
  retrieval_method: string;
}

interface CriticReport {
  groundedness_score: number;
  verdict: 'PASS' | 'REVISED' | 'WARN';
  unsupported_claims: string[];
  notes: string;
}

interface QueryResponse {
  query: string;
  intent: string;
  answer: string;
  citations: Citation[];
  data_insights: Record<string, any>;
  agent_trace: AgentStep[];
  critic: CriticReport;
  total_latency_ms: number;
  estimated_tokens: number;
  provider_used: string;
}

interface EvalCaseResult {
  question: string;
  context_relevance: number;
  faithfulness: number;
  keyword_recall: number;
  latency_ms: number;
  passed: boolean;
}

interface EvalSummary {
  total_cases: number;
  pass_rate: number;
  avg_context_relevance: number;
  avg_faithfulness: number;
  avg_keyword_recall: number;
  avg_latency_ms: number;
  results: EvalCaseResult[];
}

const SAMPLE_QUERIES = [
  'Which product had the biggest revenue drop in Q3 and what outage caused it?',
  'Compare DataPulse Analytics growth against CloudSuite EMEA churn and explain risks.',
  'What compliance and LLM cost optimization plans are in the Q3 report?',
];

export default function App() {
  const [tab, setTab] = useState<'workspace' | 'eval'>('workspace');
  const [docs, setDocs] = useState<DocumentInfo[]>([]);
  const [provider, setProvider] = useState<string>('demo');
  const [query, setQuery] = useState<string>(SAMPLE_QUERIES[0]);
  const [loading, setLoading] = useState<boolean>(false);
  const [uploading, setUploading] = useState<boolean>(false);
  const [liveSteps, setLiveSteps] = useState<AgentStep[]>([]);
  const [result, setResult] = useState<QueryResponse | null>(null);
  const [evalSummary, setEvalSummary] = useState<EvalSummary | null>(null);
  const [evalLoading, setEvalLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  const fetchDocuments = async () => {
    try {
      const res = await fetch('/api/documents');
      if (res.ok) setDocs(await res.json());
    } catch {
      // Backend might still be starting
    }
  };

  useEffect(() => {
    fetchDocuments();
  }, []);

  const handleUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setUploading(true);
    setError(null);
    const form = new FormData();
    form.append('file', file);
    try {
      const res = await fetch('/api/upload', { method: 'POST', body: form });
      if (!res.ok) {
        const err = await res.json();
        throw new Error(err.detail || 'Upload failed');
      }
      await fetchDocuments();
    } catch (err: any) {
      setError(err.message || 'Upload error');
    } finally {
      setUploading(false);
      e.target.value = '';
    }
  };

  const handleRunQuery = async (customQuery?: string) => {
    const q = (customQuery ?? query).trim();
    if (!q) return;
    setLoading(true);
    setError(null);
    setLiveSteps([]);
    setResult(null);

    try {
      const res = await fetch('/api/query/stream', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query: q, session_id: 'web_ui', top_k: 5, provider }),
      });
      if (!res.ok || !res.body) throw new Error('Streaming query failed');

      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = '';

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const events = buffer.split('\n\n');
        buffer = events.pop() || '';

        for (const rawEvent of events) {
          const lines = rawEvent.split('\n');
          const eventLine = lines.find((l) => l.startsWith('event:'));
          const dataLine = lines.find((l) => l.startsWith('data:'));
          if (!eventLine || !dataLine) continue;
          const eventName = eventLine.replace('event:', '').trim();
          const payload = JSON.parse(dataLine.replace('data:', '').trim());

          if (eventName === 'agent_step') {
            setLiveSteps((prev) => [...prev, payload]);
          } else if (eventName === 'final_result') {
            setResult(payload);
          }
        }
      }
    } catch (err: any) {
      setError(err.message || 'Query execution error');
    } finally {
      setLoading(false);
    }
  };

  const handleRunEval = async () => {
    setEvalLoading(true);
    setError(null);
    try {
      const res = await fetch('/api/eval/run', { method: 'POST' });
      if (!res.ok) throw new Error('Evaluation failed');
      setEvalSummary(await res.json());
    } catch (err: any) {
      setError(err.message || 'Eval error');
    } finally {
      setEvalLoading(false);
    }
  };

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 flex flex-col lg:flex-row">
      {/* Sidebar */}
      <aside className="w-full lg:w-80 border-b lg:border-b-0 lg:border-r border-slate-800 bg-slate-900/60 p-5 flex flex-col gap-6">
        <div className="flex items-center gap-3">
          <div className="p-2.5 rounded-xl bg-indigo-500/20 border border-indigo-400/30 text-indigo-400">
            <Cpu className="w-6 h-6" />
          </div>
          <div>
            <h1 className="font-bold text-lg tracking-tight">NexusAI</h1>
            <p className="text-xs text-slate-400">Multi-Agent Hybrid RAG</p>
          </div>
        </div>

        {/* Provider Selector */}
        <div>
          <label className="text-xs font-semibold uppercase tracking-wider text-slate-400 block mb-2">
            LLM Provider
          </label>
          <select
            value={provider}
            onChange={(e) => setProvider(e.target.value)}
            className="w-full rounded-lg bg-slate-950 border border-slate-800 px-3 py-2 text-sm focus:outline-none focus:border-indigo-500"
          >
            <option value="demo">Demo Mode (Offline Deterministic)</option>
            <option value="openai">OpenAI (GPT-4o-mini)</option>
            <option value="gemini">Google Gemini 2.0 Flash</option>
            <option value="ollama">Ollama (Local LLM)</option>
          </select>
        </div>

        {/* Upload */}
        <div>
          <label className="text-xs font-semibold uppercase tracking-wider text-slate-400 block mb-2">
            Ingest Knowledge
          </label>
          <label className="flex items-center justify-center gap-2 w-full rounded-xl border border-dashed border-slate-700 hover:border-indigo-400 bg-slate-950/60 px-4 py-3 text-sm text-slate-300 cursor-pointer transition">
            <Upload className="w-4 h-4 text-indigo-400" />
            <span>{uploading ? 'Indexing...' : 'Upload PDF, MD, TXT, CSV'}</span>
            <input
              type="file"
              accept=".pdf,.md,.txt,.csv"
              onChange={handleUpload}
              className="hidden"
            />
          </label>
        </div>

        {/* Indexed Knowledge List */}
        <div className="flex-1 overflow-y-auto">
          <div className="text-xs font-semibold uppercase tracking-wider text-slate-400 mb-2">
            Indexed Sources ({docs.length})
          </div>
          <div className="space-y-2">
            {docs.map((d) => (
              <div
                key={d.doc_id}
                className="p-3 rounded-lg bg-slate-950/80 border border-slate-800/80 flex items-start gap-2.5"
              >
                {d.doc_type === 'dataset' ? (
                  <Database className="w-4 h-4 text-emerald-400 mt-0.5 shrink-0" />
                ) : (
                  <FileText className="w-4 h-4 text-sky-400 mt-0.5 shrink-0" />
                )}
                <div className="min-w-0">
                  <p className="text-xs font-medium text-slate-200 truncate">{d.filename}</p>
                  <p className="text-[11px] text-slate-400">
                    {d.doc_type === 'dataset'
                      ? `${d.row_count} rows · ${d.columns.length} cols`
                      : `${d.chunk_count} hybrid chunks`}
                  </p>
                </div>
              </div>
            ))}
          </div>
        </div>
      </aside>

      {/* Main Content */}
      <main className="flex-1 flex flex-col min-w-0">
        {/* Top Nav */}
        <header className="border-b border-slate-800 px-6 py-4 flex items-center justify-between bg-slate-900/30">
          <div className="flex gap-2">
            <button
              onClick={() => setTab('workspace')}
              className={`px-4 py-1.5 rounded-lg text-sm font-medium flex items-center gap-2 transition ${
                tab === 'workspace'
                  ? 'bg-indigo-600 text-white'
                  : 'text-slate-400 hover:text-slate-200 hover:bg-slate-800'
              }`}
            >
              <Sparkles className="w-4 h-4" />
              Intelligence Workspace
            </button>
            <button
              onClick={() => setTab('eval')}
              className={`px-4 py-1.5 rounded-lg text-sm font-medium flex items-center gap-2 transition ${
                tab === 'eval'
                  ? 'bg-indigo-600 text-white'
                  : 'text-slate-400 hover:text-slate-200 hover:bg-slate-800'
              }`}
            >
              <FlaskConical className="w-4 h-4" />
              RAG Evaluation
            </button>
          </div>
          <span className="text-xs text-slate-400 hidden sm:inline">
            BM25 + Dense Vector + RRF Reranking + Critic Guard
          </span>
        </header>

        {error && (
          <div className="mx-6 mt-4 p-3 rounded-lg bg-rose-500/10 border border-rose-500/30 text-rose-300 text-sm">
            {error}
          </div>
        )}

        {tab === 'workspace' ? (
          <div className="p-6 space-y-6 max-w-6xl w-full mx-auto">
            {/* Query Input */}
            <div className="space-y-3">
              <div className="flex flex-wrap gap-2">
                {SAMPLE_QUERIES.map((sq, i) => (
                  <button
                    key={i}
                    onClick={() => {
                      setQuery(sq);
                      handleRunQuery(sq);
                    }}
                    className="text-xs px-3 py-1.5 rounded-full bg-slate-900 border border-slate-800 hover:border-indigo-500/60 text-slate-300 transition text-left"
                  >
                    {sq}
                  </button>
                ))}
              </div>
              <div className="flex gap-3">
                <input
                  value={query}
                  onChange={(e) => setQuery(e.target.value)}
                  onKeyDown={(e) => e.key === 'Enter' && handleRunQuery()}
                  placeholder="Ask across your PDFs, reports, and CSV datasets..."
                  className="flex-1 rounded-xl bg-slate-900 border border-slate-800 px-4 py-3 text-sm focus:outline-none focus:border-indigo-500"
                />
                <button
                  onClick={() => handleRunQuery()}
                  disabled={loading}
                  className="px-5 py-3 rounded-xl bg-indigo-600 hover:bg-indigo-500 disabled:opacity-50 font-medium text-sm flex items-center gap-2 transition"
                >
                  <Send className="w-4 h-4" />
                  {loading ? 'Running...' : 'Analyze'}
                </button>
              </div>
            </div>

            {/* Live Multi-Agent Execution Trace */}
            {liveSteps.length > 0 && (
              <div className="rounded-xl border border-slate-800 bg-slate-900/50 p-4">
                <div className="text-xs font-semibold uppercase tracking-wider text-slate-400 mb-3 flex items-center gap-2">
                  <Activity className="w-4 h-4 text-indigo-400" />
                  Live Multi-Agent Pipeline Trace
                </div>
                <div className="grid grid-cols-1 md:grid-cols-5 gap-3">
                  {liveSteps.map((step, idx) => (
                    <div
                      key={idx}
                      className="p-3 rounded-lg bg-slate-950 border border-slate-800 flex flex-col justify-between"
                    >
                      <div className="flex items-center justify-between gap-1 mb-1">
                        <span className="text-xs font-semibold text-indigo-300 flex items-center gap-1">
                          <Bot className="w-3.5 h-3.5" />
                          {step.agent}
                        </span>
                        <span className="text-[10px] px-1.5 py-0.5 rounded bg-slate-800 text-slate-300">
                          {step.duration_ms}ms
                        </span>
                      </div>
                      <p className="text-[11px] text-slate-400 leading-snug">{step.summary}</p>
                    </div>
                  ))}
                </div>
              </div>
            )}

            {/* Answer + Evidence */}
            {result && (
              <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
                {/* Synthesized Answer */}
                <div className="lg:col-span-2 rounded-xl border border-slate-800 bg-slate-900/50 p-5 space-y-4">
                  <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 pb-3">
                    <div className="flex items-center gap-2">
                      <ShieldCheck className="w-5 h-5 text-emerald-400" />
                      <span className="font-semibold text-sm">Grounded Response</span>
                      <span className="text-xs px-2 py-0.5 rounded-full bg-emerald-500/15 text-emerald-300 border border-emerald-500/30">
                        Critic: {result.critic.verdict} ({Math.round(result.critic.groundedness_score * 100)}%)
                      </span>
                    </div>
                    <div className="text-xs text-slate-400">
                      Intent: <span className="text-slate-200">{result.intent}</span> ·{' '}
                      {result.total_latency_ms}ms · ~{result.estimated_tokens} tokens
                    </div>
                  </div>
                  <div className="prose prose-invert prose-sm max-w-none whitespace-pre-wrap text-slate-200 leading-relaxed">
                    {result.answer}
                  </div>
                </div>

                {/* Citations & Pandas Insights */}
                <div className="space-y-4">
                  <div className="rounded-xl border border-slate-800 bg-slate-900/50 p-4 space-y-3">
                    <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400 flex items-center gap-2">
                      <FileText className="w-4 h-4 text-sky-400" />
                      Hybrid RAG Citations ({result.citations.length})
                    </h3>
                    {result.citations.map((c) => (
                      <div key={c.chunk_id} className="p-3 rounded-lg bg-slate-950 border border-slate-800 space-y-1">
                        <div className="flex items-center justify-between text-xs">
                          <span className="font-mono text-sky-300">{c.chunk_id}</span>
                          <span className="text-slate-400">score: {c.score}</span>
                        </div>
                        <p className="text-[11px] text-slate-400 line-clamp-3">{c.snippet}</p>
                      </div>
                    ))}
                  </div>

                  {result.data_insights?.available && (
                    <div className="rounded-xl border border-slate-800 bg-slate-900/50 p-4 space-y-3">
                      <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400 flex items-center gap-2">
                        <BarChart3 className="w-4 h-4 text-emerald-400" />
                        Pandas Analyst Insights
                      </h3>
                      {Object.entries(result.data_insights.datasets || {}).map(
                        ([fname, ds]: [string, any]) => (
                          <div key={fname} className="space-y-2 text-xs">
                            <p className="font-medium text-emerald-300">{fname}</p>
                            {ds.period_changes?.slice(0, 3).map((pc: any, i: number) => (
                              <div
                                key={i}
                                className="flex justify-between p-2 rounded bg-slate-950 border border-slate-800"
                              >
                                <span className="text-slate-300">{pc.segment}</span>
                                <span
                                  className={
                                    pc.pct_change < 0 ? 'text-rose-400' : 'text-emerald-400'
                                  }
                                >
                                  {pc.pct_change > 0 ? '+' : ''}
                                  {pc.pct_change}%
                                </span>
                              </div>
                            ))}
                          </div>
                        )
                      )}
                    </div>
                  )}
                </div>
              </div>
            )}
          </div>
        ) : (
          /* Evaluation Tab */
          <div className="p-6 space-y-6 max-w-5xl w-full mx-auto">
            <div className="flex items-center justify-between">
              <div>
                <h2 className="text-lg font-semibold">Automated RAG & Agent Evaluation</h2>
                <p className="text-sm text-slate-400">
                  Measures Context Relevance, Critic Faithfulness, Keyword Recall, and Latency.
                </p>
              </div>
              <button
                onClick={handleRunEval}
                disabled={evalLoading}
                className="px-4 py-2 rounded-xl bg-indigo-600 hover:bg-indigo-500 disabled:opacity-50 text-sm font-medium transition"
              >
                {evalLoading ? 'Running Benchmark...' : 'Run Benchmark Suite'}
              </button>
            </div>

            {evalSummary && (
              <>
                <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
                  <div className="p-4 rounded-xl bg-slate-900 border border-slate-800">
                    <div className="text-xs text-slate-400">Pass Rate</div>
                    <div className="text-2xl font-bold text-emerald-400">
                      {Math.round(evalSummary.pass_rate * 100)}%
                    </div>
                  </div>
                  <div className="p-4 rounded-xl bg-slate-900 border border-slate-800">
                    <div className="text-xs text-slate-400">Avg Faithfulness</div>
                    <div className="text-2xl font-bold text-indigo-400">
                      {evalSummary.avg_faithfulness}
                    </div>
                  </div>
                  <div className="p-4 rounded-xl bg-slate-900 border border-slate-800">
                    <div className="text-xs text-slate-400">Avg Context Relevance</div>
                    <div className="text-2xl font-bold text-sky-400">
                      {evalSummary.avg_context_relevance}
                    </div>
                  </div>
                  <div className="p-4 rounded-xl bg-slate-900 border border-slate-800">
                    <div className="text-xs text-slate-400">Avg Latency</div>
                    <div className="text-2xl font-bold text-slate-200">
                      {evalSummary.avg_latency_ms}ms
                    </div>
                  </div>
                </div>

                <div className="rounded-xl border border-slate-800 overflow-hidden">
                  <table className="w-full text-left text-sm">
                    <thead className="bg-slate-900 text-slate-400 text-xs uppercase">
                      <tr>
                        <th className="p-3">Benchmark Question</th>
                        <th className="p-3">Relevance</th>
                        <th className="p-3">Faithfulness</th>
                        <th className="p-3">Recall</th>
                        <th className="p-3">Status</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-800 bg-slate-950">
                      {evalSummary.results.map((r, i) => (
                        <tr key={i}>
                          <td className="p-3 text-slate-200">{r.question}</td>
                          <td className="p-3 font-mono">{r.context_relevance}</td>
                          <td className="p-3 font-mono">{r.faithfulness}</td>
                          <td className="p-3 font-mono">{r.keyword_recall}</td>
                          <td className="p-3">
                            <span className="inline-flex items-center gap-1 text-xs text-emerald-400">
                              <CheckCircle2 className="w-3.5 h-3.5" />
                              {r.passed ? 'PASS' : 'FAIL'}
                            </span>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </>
            )}
          </div>
        )}
      </main>
    </div>
  );
}
