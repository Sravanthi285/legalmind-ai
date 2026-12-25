import React, { useCallback, useEffect, useState } from 'react';
import {
  deleteDocument,
  deleteSession,
  fetchCurrentUser,
  fetchDocuments,
  fetchHealth,
  fetchSessionMessages,
  fetchSessions,
  ingestUrl,
  setAuthToken,
  streamChatQuery,
  uploadDocuments,
} from './api';
import { ChatArea } from './components/ChatArea';
import { CitationDrawer } from './components/CitationDrawer';
import { EvalDashboard } from './components/EvalDashboard';
import { LoginModal } from './components/LoginModal';
import { Sidebar } from './components/Sidebar';
import type {
  AccessLevel,
  AuthUser,
  ChatMessage,
  ChatSessionSummary,
  CitationItem,
  DocumentItem,
  HealthStatus,
  SearchMode,
} from './types';

export default function App() {
  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [documents, setDocuments] = useState<DocumentItem[]>([]);
  const [sessions, setSessions] = useState<ChatSessionSummary[]>([]);
  const [activeSessionId, setActiveSessionId] = useState<string | null>(null);
  const [activeView, setActiveView] = useState<'chat' | 'eval'>('chat');
  const [currentUser, setCurrentUser] = useState<AuthUser | null>(null);
  const [showLogin, setShowLogin] = useState(false);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [userRole, setUserRole] = useState<AccessLevel>('admin');
  const [searchMode, setSearchMode] = useState<SearchMode>('hybrid');
  const [useReranker, setUseReranker] = useState(true);
  const [uploading, setUploading] = useState(false);
  const [isStreaming, setIsStreaming] = useState(false);
  const [toast, setToast] = useState<{ type: 'ok' | 'err'; text: string } | null>(null);

  const [drawerCitations, setDrawerCitations] = useState<CitationItem[]>([]);
  const [activeCitationIdx, setActiveCitationIdx] = useState<number | null>(null);

  const notify = useCallback((type: 'ok' | 'err', text: string) => {
    setToast({ type, text });
    window.setTimeout(() => setToast((cur) => (cur?.text === text ? null : cur)), 4500);
  }, []);

  const refreshAll = useCallback(async () => {
    try {
      const [h, d, s] = await Promise.all([fetchHealth(), fetchDocuments(), fetchSessions()]);
      setHealth(h);
      setDocuments(d);
      setSessions(s);
    } catch {
      notify('err', 'Cannot reach backend on port 8000. Start FastAPI with uvicorn first.');
    }
  }, []);

  useEffect(() => {
    refreshAll();
    fetchCurrentUser().then((u) => {
      if (u) {
        setCurrentUser(u);
        setUserRole(u.role);
      }
    });
  }, [refreshAll]);

  const handleAuthenticated = async (user: AuthUser) => {
    setCurrentUser(user);
    setUserRole(user.role);
    notify('ok', `Signed in as ${user.full_name || user.email} (${user.role}).`);
    await refreshAll();
  };

  const handleLogout = async () => {
    setAuthToken(null);
    setCurrentUser(null);
    notify('ok', 'Signed out. Returned to preview mode.');
    await refreshAll();
  };

  const handleUploadFiles = async (files: File[], accessLevel: AccessLevel) => {
    setUploading(true);
    try {
      const added = await uploadDocuments(files, accessLevel);
      notify('ok', `Indexed ${added.length} document(s) successfully.`);
      await refreshAll();
    } catch (err) {
      notify('err', err instanceof Error ? err.message : 'Upload failed.');
    } finally {
      setUploading(false);
    }
  };

  const handleIngestUrl = async (url: string, accessLevel: AccessLevel) => {
    setUploading(true);
    try {
      const doc = await ingestUrl(url, accessLevel);
      notify('ok', `Indexed URL "${doc.filename}".`);
      await refreshAll();
    } catch (err) {
      notify('err', err instanceof Error ? err.message : 'URL ingestion failed.');
    } finally {
      setUploading(false);
    }
  };

  const handleDeleteDocument = async (id: string) => {
    try {
      await deleteDocument(id);
      notify('ok', 'Document removed from index.');
      await refreshAll();
    } catch (err) {
      notify('err', err instanceof Error ? err.message : 'Delete failed.');
    }
  };

  const handleSelectSession = async (id: string) => {
    try {
      const detail = await fetchSessionMessages(id);
      setActiveSessionId(detail.id);
      setMessages(detail.messages);
      setActiveView('chat');
      setDrawerCitations([]);
      setActiveCitationIdx(null);
    } catch (err) {
      notify('err', err instanceof Error ? err.message : 'Failed to load conversation.');
    }
  };

  const handleDeleteSession = async (id: string) => {
    try {
      await deleteSession(id);
      if (activeSessionId === id) {
        setActiveSessionId(null);
        setMessages([]);
      }
      await refreshAll();
    } catch (err) {
      notify('err', err instanceof Error ? err.message : 'Failed to delete session.');
    }
  };

  const handleNewChat = () => {
    setActiveSessionId(null);
    setMessages([]);
    setActiveView('chat');
    setDrawerCitations([]);
    setActiveCitationIdx(null);
  };

  const handleSend = async (query: string) => {
    const userMsg: ChatMessage = {
      id: `user-${Date.now()}`,
      role: 'user',
      content: query,
      citations: [],
      created_at: new Date().toISOString(),
    };
    const assistantTempId = `asst-${Date.now()}`;
    const assistantMsg: ChatMessage = {
      id: assistantTempId,
      role: 'assistant',
      content: '',
      citations: [],
      created_at: new Date().toISOString(),
      isStreaming: true,
    };

    setMessages((prev) => [...prev, userMsg, assistantMsg]);
    setIsStreaming(true);

    try {
      await streamChatQuery(
        {
          query,
          session_id: activeSessionId,
          user_role: userRole,
          search_mode: searchMode,
          use_cache: true,
          use_reranker: useReranker,
          use_query_rewrite: true,
        },
        {
          onMeta: ({ session_id, citations, rewritten_query }) => {
            setActiveSessionId(session_id);
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantTempId
                  ? { ...m, citations, rewritten_query: rewritten_query ?? null }
                  : m
              )
            );
          },
          onToken: (text) => {
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantTempId ? { ...m, content: m.content + text } : m
              )
            );
          },
          onDone: ({ message_id, metrics, citations }) => {
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantTempId
                  ? {
                      ...m,
                      id: message_id,
                      metrics,
                      citations: citations ?? m.citations,
                      isStreaming: false,
                    }
                  : m
              )
            );
          },
          onError: (message) => {
            notify('err', message);
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantTempId
                  ? { ...m, content: m.content || `Error: ${message}`, isStreaming: false }
                  : m
              )
            );
          },
        }
      );
      await refreshAll();
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Streaming failed.';
      notify('err', msg);
      setMessages((prev) =>
        prev.map((m) =>
          m.id === assistantTempId ? { ...m, content: `Error: ${msg}`, isStreaming: false } : m
        )
      );
    } finally {
      setIsStreaming(false);
    }
  };

  const handleInspectCitation = (citations: CitationItem[], activeIndex?: number) => {
    setDrawerCitations(citations);
    setActiveCitationIdx(activeIndex ?? citations[0]?.index ?? null);
  };

  return (
    <div className="relative flex h-screen w-screen overflow-hidden">
      <Sidebar
        documents={documents}
        sessions={sessions}
        activeSessionId={activeSessionId}
        activeView={activeView}
        currentUser={currentUser}
        uploading={uploading}
        onChangeView={(view) => {
          setActiveView(view);
          if (view === 'eval') setDrawerCitations([]);
        }}
        onOpenLogin={() => setShowLogin(true)}
        onLogout={handleLogout}
        onNewChat={handleNewChat}
        onSelectSession={handleSelectSession}
        onDeleteSession={handleDeleteSession}
        onUploadFiles={handleUploadFiles}
        onIngestUrl={handleIngestUrl}
        onDeleteDocument={handleDeleteDocument}
      />

      {activeView === 'chat' ? (
        <>
          <ChatArea
            messages={messages}
            health={health}
            isStreaming={isStreaming}
            userRole={currentUser ? currentUser.role : userRole}
            currentUser={currentUser}
            searchMode={searchMode}
            useReranker={useReranker}
            onChangeRole={setUserRole}
            onChangeSearchMode={setSearchMode}
            onToggleReranker={setUseReranker}
            onSend={handleSend}
            onInspectCitation={handleInspectCitation}
          />

          <CitationDrawer
            citations={drawerCitations}
            activeIndex={activeCitationIdx}
            onClose={() => {
              setDrawerCitations([]);
              setActiveCitationIdx(null);
            }}
            onSelectIndex={setActiveCitationIdx}
          />
        </>
      ) : (
        <EvalDashboard userRole={currentUser ? currentUser.role : userRole} onNotify={notify} />
      )}

      {showLogin && (
        <LoginModal
          onClose={() => setShowLogin(false)}
          onAuthenticated={handleAuthenticated}
        />
      )}

      {toast && (
        <div
          className={`fixed bottom-5 right-5 z-50 rounded-xl px-4 py-2.5 text-xs font-medium shadow-lg ${
            toast.type === 'ok'
              ? 'bg-emerald-600 text-white'
              : 'bg-rose-600 text-white'
          }`}
        >
          {toast.text}
        </div>
      )}
    </div>
  );
}
