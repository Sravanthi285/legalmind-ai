import React, { useRef, useState } from 'react';
import {
  BarChart3,
  FileText,
  Globe,
  Loader2,
  LogIn,
  LogOut,
  MessageSquare,
  MessageSquarePlus,
  Scale,
  Shield,
  Trash2,
  Upload,
  UserCheck,
} from 'lucide-react';
import type { AccessLevel, AuthUser, ChatSessionSummary, DocumentItem } from '../types';

interface SidebarProps {
  documents: DocumentItem[];
  sessions: ChatSessionSummary[];
  activeSessionId: string | null;
  activeView: 'chat' | 'eval';
  currentUser: AuthUser | null;
  uploading: boolean;
  onChangeView: (view: 'chat' | 'eval') => void;
  onOpenLogin: () => void;
  onLogout: () => void;
  onNewChat: () => void;
  onSelectSession: (id: string) => void;
  onDeleteSession: (id: string) => void;
  onUploadFiles: (files: File[], accessLevel: AccessLevel) => void;
  onIngestUrl: (url: string, accessLevel: AccessLevel) => void;
  onDeleteDocument: (id: string) => void;
}

const ROLE_BADGE_COLORS: Record<string, string> = {
  public: 'bg-emerald-500/15 text-emerald-300 border-emerald-500/30',
  associate: 'bg-sky-500/15 text-sky-300 border-sky-500/30',
  partner: 'bg-amber-500/15 text-amber-300 border-amber-500/30',
  admin: 'bg-rose-500/15 text-rose-300 border-rose-500/30',
};

export const Sidebar: React.FC<SidebarProps> = ({
  documents,
  sessions,
  activeSessionId,
  activeView,
  currentUser,
  uploading,
  onChangeView,
  onOpenLogin,
  onLogout,
  onNewChat,
  onSelectSession,
  onDeleteSession,
  onUploadFiles,
  onIngestUrl,
  onDeleteDocument,
}) => {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [tab, setTab] = useState<'docs' | 'chats'>('docs');
  const [uploadRole, setUploadRole] = useState<AccessLevel>('public');
  const [urlValue, setUrlValue] = useState('');

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const selected = e.target.files ? Array.from(e.target.files) : [];
    if (selected.length > 0) {
      onUploadFiles(selected, uploadRole);
      e.target.value = '';
    }
  };

  const handleUrlSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (!urlValue.trim() || uploading) return;
    onIngestUrl(urlValue.trim(), uploadRole);
    setUrlValue('');
  };

  return (
    <aside className="flex h-full w-80 shrink-0 flex-col border-r border-slate-800 bg-slate-950 text-slate-100">
      {/* Brand */}
      <div className="flex items-center justify-between border-b border-slate-800 px-4 py-4">
        <div className="flex items-center gap-2.5">
          <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-indigo-600 text-white shadow-lg shadow-indigo-500/20">
            <Scale className="h-5 w-5" />
          </div>
          <div>
            <h1 className="text-sm font-semibold tracking-tight text-white">LegalMind AI</h1>
            <p className="text-[11px] text-slate-400">Enterprise RAG Platform</p>
          </div>
        </div>
        <button
          onClick={onNewChat}
          title="New conversation"
          className="rounded-lg border border-slate-700 bg-slate-900 p-2 text-slate-300 transition hover:border-indigo-500 hover:text-white"
        >
          <MessageSquarePlus className="h-4 w-4" />
        </button>
      </div>

      {/* View Switcher: Chat vs Evaluation Dashboard */}
      <div className="grid grid-cols-2 gap-1.5 border-b border-slate-800 px-3 py-2.5 text-xs font-medium">
        <button
          onClick={() => onChangeView('chat')}
          className={`flex items-center justify-center gap-1.5 rounded-lg py-2 transition ${
            activeView === 'chat'
              ? 'bg-indigo-600 text-white shadow-sm'
              : 'bg-slate-900 text-slate-400 hover:text-slate-200'
          }`}
        >
          <MessageSquare className="h-3.5 w-3.5" />
          Chat
        </button>
        <button
          onClick={() => onChangeView('eval')}
          className={`flex items-center justify-center gap-1.5 rounded-lg py-2 transition ${
            activeView === 'eval'
              ? 'bg-indigo-600 text-white shadow-sm'
              : 'bg-slate-900 text-slate-400 hover:text-slate-200'
          }`}
        >
          <BarChart3 className="h-3.5 w-3.5" />
          Eval Dashboard
        </button>
      </div>

      {/* Tabs */}
      <div className="grid grid-cols-2 gap-1 border-b border-slate-800 p-2 text-xs font-medium">
        <button
          onClick={() => setTab('docs')}
          className={`rounded-lg py-2 transition ${
            tab === 'docs'
              ? 'bg-slate-800 text-white'
              : 'text-slate-400 hover:bg-slate-900 hover:text-slate-200'
          }`}
        >
          Knowledge Base ({documents.length})
        </button>
        <button
          onClick={() => setTab('chats')}
          className={`rounded-lg py-2 transition ${
            tab === 'chats'
              ? 'bg-slate-800 text-white'
              : 'text-slate-400 hover:bg-slate-900 hover:text-slate-200'
          }`}
        >
          History ({sessions.length})
        </button>
      </div>

      {tab === 'docs' ? (
        <div className="flex flex-1 flex-col overflow-hidden">
          {/* Upload Controls */}
          <div className="space-y-3 border-b border-slate-800 p-3.5">
            <div className="flex items-center justify-between text-[11px] text-slate-400">
              <span className="flex items-center gap-1 font-medium">
                <Shield className="h-3.5 w-3.5 text-indigo-400" />
                Document Access Level
              </span>
              <select
                value={uploadRole}
                onChange={(e) => setUploadRole(e.target.value as AccessLevel)}
                className="rounded-md border border-slate-700 bg-slate-900 px-2 py-1 text-[11px] font-medium text-slate-200 outline-none focus:border-indigo-500"
              >
                <option value="public">Public</option>
                <option value="associate">Associate</option>
                <option value="partner">Partner</option>
                <option value="admin">Admin Only</option>
              </select>
            </div>

            <input
              ref={fileInputRef}
              type="file"
              accept=".pdf,.docx,.txt,.md"
              multiple
              onChange={handleFileChange}
              className="hidden"
            />
            <button
              onClick={() => fileInputRef.current?.click()}
              disabled={uploading}
              className="flex w-full items-center justify-center gap-2 rounded-xl border border-dashed border-slate-700 bg-slate-900/70 px-3 py-3 text-xs font-medium text-slate-200 transition hover:border-indigo-500 hover:bg-slate-900 disabled:cursor-not-allowed disabled:opacity-60"
            >
              {uploading ? (
                <>
                  <Loader2 className="h-4 w-4 animate-spin text-indigo-400" />
                  Parsing & indexing…
                </>
              ) : (
                <>
                  <Upload className="h-4 w-4 text-indigo-400" />
                  Upload PDF, DOCX, TXT or MD
                </>
              )}
            </button>

            <form onSubmit={handleUrlSubmit} className="flex gap-1.5">
              <div className="relative flex-1">
                <Globe className="pointer-events-none absolute left-2.5 top-2.5 h-3.5 w-3.5 text-slate-500" />
                <input
                  type="url"
                  value={urlValue}
                  onChange={(e) => setUrlValue(e.target.value)}
                  placeholder="https://example.com/policy"
                  className="w-full rounded-lg border border-slate-700 bg-slate-900 py-2 pl-8 pr-2 text-xs text-slate-200 placeholder-slate-500 outline-none focus:border-indigo-500"
                />
              </div>
              <button
                type="submit"
                disabled={uploading || !urlValue.trim()}
                className="rounded-lg bg-slate-800 px-2.5 text-xs font-medium text-slate-200 transition hover:bg-indigo-600 hover:text-white disabled:opacity-40"
              >
                Add
              </button>
            </form>
          </div>

          {/* Document List */}
          <div className="flex-1 space-y-2 overflow-y-auto p-3">
            {documents.length === 0 ? (
              <div className="rounded-xl border border-slate-800/80 bg-slate-900/40 p-4 text-center text-xs text-slate-400">
                No documents indexed yet. Upload a contract, policy PDF, or URL above to start asking cited questions.
              </div>
            ) : (
              documents.map((doc) => (
                <div
                  key={doc.id}
                  className="group rounded-xl border border-slate-800 bg-slate-900/60 p-3 transition hover:border-slate-700"
                >
                  <div className="flex items-start justify-between gap-2">
                    <div className="flex min-w-0 items-start gap-2">
                      {doc.source_type === 'url' ? (
                        <Globe className="mt-0.5 h-4 w-4 shrink-0 text-sky-400" />
                      ) : (
                        <FileText className="mt-0.5 h-4 w-4 shrink-0 text-indigo-400" />
                      )}
                      <p className="truncate text-xs font-medium text-slate-100" title={doc.filename}>
                        {doc.filename}
                      </p>
                    </div>
                    <button
                      onClick={() => onDeleteDocument(doc.id)}
                      title="Delete document"
                      className="rounded p-1 text-slate-500 opacity-0 transition hover:bg-slate-800 hover:text-rose-400 group-hover:opacity-100"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  </div>
                  <div className="mt-2 flex flex-wrap items-center gap-1.5 text-[10px]">
                    <span
                      className={`rounded-full border px-2 py-0.5 font-medium uppercase ${
                        ROLE_BADGE_COLORS[doc.access_level] || ROLE_BADGE_COLORS.public
                      }`}
                    >
                      {doc.access_level}
                    </span>
                    <span className="rounded-full bg-slate-800 px-2 py-0.5 text-slate-300">
                      {doc.page_count}p · {doc.chunk_count} chunks
                    </span>
                    {doc.ocr_used && (
                      <span className="rounded-full bg-violet-500/20 px-2 py-0.5 font-medium text-violet-300">
                        OCR
                      </span>
                    )}
                  </div>
                </div>
              ))
            )}
          </div>
        </div>
      ) : (
        <div className="flex-1 space-y-1.5 overflow-y-auto p-3">
          {sessions.length === 0 ? (
            <p className="p-4 text-center text-xs text-slate-400">No conversations yet.</p>
          ) : (
            sessions.map((s) => (
              <div
                key={s.id}
                onClick={() => onSelectSession(s.id)}
                className={`group flex cursor-pointer items-center justify-between gap-2 rounded-xl border px-3 py-2.5 text-xs transition ${
                  activeSessionId === s.id
                    ? 'border-indigo-500/50 bg-indigo-500/15 text-white'
                    : 'border-transparent text-slate-300 hover:bg-slate-900'
                }`}
              >
                <div className="min-w-0">
                  <p className="truncate font-medium">{s.title}</p>
                  <p className="mt-0.5 text-[10px] text-slate-500">{s.message_count} messages</p>
                </div>
                <button
                  onClick={(e) => {
                    e.stopPropagation();
                    onDeleteSession(s.id);
                  }}
                  className="rounded p-1 text-slate-500 opacity-0 transition hover:bg-slate-800 hover:text-rose-400 group-hover:opacity-100"
                >
                  <Trash2 className="h-3.5 w-3.5" />
                </button>
              </div>
            ))
          )}
        </div>
      )}

      {/* Auth / JWT RBAC Footer */}
      <div className="border-t border-slate-800 p-3">
        {currentUser ? (
          <div className="flex items-center justify-between gap-2 rounded-xl bg-slate-900 px-3 py-2">
            <div className="flex min-w-0 items-center gap-2">
              <UserCheck className="h-4 w-4 shrink-0 text-emerald-400" />
              <div className="min-w-0">
                <p className="truncate text-xs font-medium text-white">
                  {currentUser.full_name || currentUser.email}
                </p>
                <p className="text-[10px] uppercase text-emerald-300">
                  JWT Role: {currentUser.role}
                </p>
              </div>
            </div>
            <button
              onClick={onLogout}
              title="Sign out"
              className="rounded-lg p-1.5 text-slate-400 transition hover:bg-slate-800 hover:text-rose-400"
            >
              <LogOut className="h-3.5 w-3.5" />
            </button>
          </div>
        ) : (
          <button
            onClick={onOpenLogin}
            className="flex w-full items-center justify-center gap-2 rounded-xl border border-indigo-500/40 bg-indigo-600/15 py-2 text-xs font-medium text-indigo-300 transition hover:bg-indigo-600 hover:text-white"
          >
            <LogIn className="h-3.5 w-3.5" />
            Sign In (JWT RBAC Demo)
          </button>
        )}
      </div>
    </aside>
  );
};
