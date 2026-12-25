import type {
  AccessLevel,
  AnalyticsData,
  AuthUser,
  ChatMessage,
  ChatSessionSummary,
  CitationItem,
  DocumentItem,
  EvalRun,
  EvalSample,
  EvalStrategy,
  HealthStatus,
  ResponseMetrics,
  SearchMode,
} from './types';

const TOKEN_KEY = 'legalmind_jwt';

export function getAuthToken(): string | null {
  return localStorage.getItem(TOKEN_KEY);
}

export function setAuthToken(token: string | null): void {
  if (token) localStorage.setItem(TOKEN_KEY, token);
  else localStorage.removeItem(TOKEN_KEY);
}

function authHeaders(extra?: Record<string, string>): Record<string, string> {
  const token = getAuthToken();
  return {
    ...(extra || {}),
    ...(token ? { Authorization: `Bearer ${token}` } : {}),
  };
}

async function parseError(res: Response): Promise<string> {
  try {
    const body = await res.json();
    return body.detail || body.message || `Request failed (${res.status})`;
  } catch {
    return `Request failed (${res.status})`;
  }
}

export async function loginUser(
  email: string,
  password: string
): Promise<{ access_token: string; user: AuthUser }> {
  const res = await fetch('/api/auth/login', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ email, password }),
  });
  if (!res.ok) throw new Error(await parseError(res));
  const data = await res.json();
  setAuthToken(data.access_token);
  return data;
}

export async function registerUser(params: {
  email: string;
  password: string;
  full_name: string;
  role: AccessLevel;
}): Promise<{ access_token: string; user: AuthUser }> {
  const res = await fetch('/api/auth/register', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params),
  });
  if (!res.ok) throw new Error(await parseError(res));
  const data = await res.json();
  setAuthToken(data.access_token);
  return data;
}

export async function fetchCurrentUser(): Promise<AuthUser | null> {
  const token = getAuthToken();
  if (!token) return null;
  const res = await fetch('/api/auth/me', { headers: authHeaders() });
  if (!res.ok) {
    setAuthToken(null);
    return null;
  }
  return res.json();
}

export async function fetchHealth(): Promise<HealthStatus> {
  const res = await fetch('/api/health');
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function fetchDocuments(): Promise<DocumentItem[]> {
  const res = await fetch('/api/documents', { headers: authHeaders() });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function uploadDocuments(
  files: File[],
  accessLevel: AccessLevel
): Promise<DocumentItem[]> {
  const form = new FormData();
  files.forEach((f) => form.append('files', f));
  form.append('access_level', accessLevel);

  const res = await fetch('/api/documents/upload', {
    method: 'POST',
    headers: authHeaders(),
    body: form,
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function ingestUrl(
  url: string,
  accessLevel: AccessLevel,
  title?: string
): Promise<DocumentItem> {
  const res = await fetch('/api/documents/url', {
    method: 'POST',
    headers: authHeaders({ 'Content-Type': 'application/json' }),
    body: JSON.stringify({ url, access_level: accessLevel, title: title || undefined }),
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function deleteDocument(id: string): Promise<void> {
  const res = await fetch(`/api/documents/${id}`, {
    method: 'DELETE',
    headers: authHeaders(),
  });
  if (!res.ok) throw new Error(await parseError(res));
}

export async function fetchSessions(): Promise<ChatSessionSummary[]> {
  const res = await fetch('/api/sessions');
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function fetchSessionMessages(
  sessionId: string
): Promise<{ id: string; title: string; messages: ChatMessage[] }> {
  const res = await fetch(`/api/sessions/${sessionId}`);
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function deleteSession(sessionId: string): Promise<void> {
  const res = await fetch(`/api/sessions/${sessionId}`, { method: 'DELETE' });
  if (!res.ok) throw new Error(await parseError(res));
}

// --- Phase 2: Evaluation & Analytics API ---

export async function fetchEvalDataset(): Promise<EvalSample[]> {
  const res = await fetch('/api/eval/dataset');
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function fetchEvalRuns(): Promise<EvalRun[]> {
  const res = await fetch('/api/eval/runs');
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function runEvaluation(params: {
  name: string;
  user_role: AccessLevel;
  strategies: EvalStrategy[];
  samples: EvalSample[];
  top_k: number;
}): Promise<EvalRun> {
  const res = await fetch('/api/eval/run', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params),
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function deleteEvalRun(runId: string): Promise<void> {
  const res = await fetch(`/api/eval/runs/${runId}`, { method: 'DELETE' });
  if (!res.ok) throw new Error(await parseError(res));
}

export async function fetchAnalytics(): Promise<AnalyticsData> {
  const res = await fetch('/api/analytics');
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export interface StreamHandlers {
  onMeta: (data: {
    session_id: string;
    citations: CitationItem[];
    rewritten_query?: string | null;
  }) => void;
  onToken: (text: string) => void;
  onDone: (data: {
    message_id: string;
    metrics: ResponseMetrics;
    citations?: CitationItem[];
  }) => void;
  onError: (message: string) => void;
}

/**
 * Consume Server-Sent Events (SSE) from POST /api/chat/stream using fetch + ReadableStream.
 */
export async function streamChatQuery(
  params: {
    query: string;
    session_id?: string | null;
    user_role: AccessLevel;
    search_mode: SearchMode;
    use_cache?: boolean;
    use_reranker?: boolean;
    use_query_rewrite?: boolean;
  },
  handlers: StreamHandlers,
  signal?: AbortSignal
): Promise<void> {
  const res = await fetch('/api/chat/stream', {
    method: 'POST',
    headers: authHeaders({ 'Content-Type': 'application/json' }),
    body: JSON.stringify(params),
    signal,
  });

  if (!res.ok || !res.body) {
    handlers.onError(await parseError(res));
    return;
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    const rawEvents = buffer.split('\n\n');
    buffer = rawEvents.pop() || '';

    for (const raw of rawEvents) {
      let eventName = 'message';
      let dataLine = '';
      for (const line of raw.split('\n')) {
        if (line.startsWith('event:')) eventName = line.slice(6).trim();
        else if (line.startsWith('data:')) dataLine += line.slice(5).trim();
      }
      if (!dataLine) continue;

      try {
        const parsed = JSON.parse(dataLine);
        if (eventName === 'meta') handlers.onMeta(parsed);
        else if (eventName === 'token') handlers.onToken(parsed.text || '');
        else if (eventName === 'done') handlers.onDone(parsed);
        else if (eventName === 'error') handlers.onError(parsed.message || 'Streaming error');
      } catch {
        handlers.onError('Received malformed stream payload.');
      }
    }
  }
}
