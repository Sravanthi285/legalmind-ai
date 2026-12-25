import React, { useState } from 'react';
import { Loader2, Lock, Shield, X } from 'lucide-react';
import { loginUser, registerUser } from '../api';
import type { AccessLevel, AuthUser } from '../types';

interface LoginModalProps {
  onClose: () => void;
  onAuthenticated: (user: AuthUser) => void;
}

const DEMO_ACCOUNTS: { label: string; email: string; pw: string; role: AccessLevel }[] = [
  { label: 'Admin', email: 'admin@legalmind.ai', pw: 'admin123', role: 'admin' },
  { label: 'Partner', email: 'partner@legalmind.ai', pw: 'partner123', role: 'partner' },
  { label: 'Associate', email: 'associate@legalmind.ai', pw: 'associate123', role: 'associate' },
  { label: 'Guest', email: 'guest@legalmind.ai', pw: 'guest123', role: 'public' },
];

export const LoginModal: React.FC<LoginModalProps> = ({ onClose, onAuthenticated }) => {
  const [mode, setMode] = useState<'login' | 'register'>('login');
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [fullName, setFullName] = useState('');
  const [role, setRole] = useState<AccessLevel>('associate');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setLoading(true);
    setError('');
    try {
      const res =
        mode === 'login'
          ? await loginUser(email, password)
          : await registerUser({ email, password, full_name: fullName, role });
      onAuthenticated(res.user);
      onClose();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Authentication failed.');
    } finally {
      setLoading(false);
    }
  };

  const handleDemoLogin = async (acct: (typeof DEMO_ACCOUNTS)[number]) => {
    setLoading(true);
    setError('');
    try {
      const res = await loginUser(acct.email, acct.pw);
      onAuthenticated(res.user);
      onClose();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Demo login failed.');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/60 p-4 backdrop-blur-sm">
      <div className="w-full max-w-md rounded-2xl border border-slate-200 bg-white p-6 shadow-2xl">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-2">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-indigo-600 text-white">
              <Lock className="h-4 w-4" />
            </div>
            <div>
              <h2 className="text-sm font-semibold text-slate-900">
                {mode === 'login' ? 'Sign in with JWT RBAC' : 'Create Account'}
              </h2>
              <p className="text-[11px] text-slate-500">
                Server enforces your verified token role on every search
              </p>
            </div>
          </div>
          <button
            onClick={onClose}
            className="rounded-lg p-1.5 text-slate-400 hover:bg-slate-100 hover:text-slate-700"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        {/* One-click Demo RBAC Accounts */}
        <div className="mt-4 rounded-xl border border-indigo-100 bg-indigo-50/60 p-3">
          <p className="mb-2 flex items-center gap-1 text-[11px] font-semibold text-indigo-800">
            <Shield className="h-3.5 w-3.5" />
            1-Click Demo Roles
          </p>
          <div className="grid grid-cols-2 gap-2">
            {DEMO_ACCOUNTS.map((acct) => (
              <button
                key={acct.email}
                type="button"
                disabled={loading}
                onClick={() => handleDemoLogin(acct)}
                className="rounded-lg border border-indigo-200 bg-white px-2.5 py-2 text-left text-xs transition hover:border-indigo-500 hover:bg-indigo-50 disabled:opacity-50"
              >
                <span className="block font-semibold text-slate-900">{acct.label}</span>
                <span className="block truncate text-[10px] text-slate-500">{acct.email}</span>
              </button>
            ))}
          </div>
        </div>

        <form onSubmit={handleSubmit} className="mt-4 space-y-3">
          {mode === 'register' && (
            <input
              type="text"
              required
              value={fullName}
              onChange={(e) => setFullName(e.target.value)}
              placeholder="Full name"
              className="w-full rounded-xl border border-slate-300 px-3 py-2 text-sm outline-none focus:border-indigo-500"
            />
          )}
          <input
            type="email"
            required
            value={email}
            onChange={(e) => setEmail(e.target.value)}
            placeholder="Email address"
            className="w-full rounded-xl border border-slate-300 px-3 py-2 text-sm outline-none focus:border-indigo-500"
          />
          <input
            type="password"
            required
            minLength={mode === 'register' ? 6 : 1}
            value={password}
            onChange={(e) => setPassword(e.target.value)}
            placeholder="Password"
            className="w-full rounded-xl border border-slate-300 px-3 py-2 text-sm outline-none focus:border-indigo-500"
          />
          {mode === 'register' && (
            <select
              value={role}
              onChange={(e) => setRole(e.target.value as AccessLevel)}
              className="w-full rounded-xl border border-slate-300 px-3 py-2 text-sm outline-none focus:border-indigo-500"
            >
              <option value="public">Public (Lowest privilege)</option>
              <option value="associate">Associate</option>
            </select>
          )}

          {error && (
            <p className="rounded-lg bg-rose-50 px-3 py-2 text-xs text-rose-700">{error}</p>
          )}

          <button
            type="submit"
            disabled={loading}
            className="flex w-full items-center justify-center gap-2 rounded-xl bg-indigo-600 py-2.5 text-sm font-semibold text-white transition hover:bg-indigo-700 disabled:opacity-60"
          >
            {loading && <Loader2 className="h-4 w-4 animate-spin" />}
            {mode === 'login' ? 'Sign In' : 'Register'}
          </button>
        </form>

        <p className="mt-3 text-center text-xs text-slate-500">
          {mode === 'login' ? "Don't have an account?" : 'Already have an account?'}{' '}
          <button
            type="button"
            onClick={() => {
              setMode(mode === 'login' ? 'register' : 'login');
              setError('');
            }}
            className="font-semibold text-indigo-600 hover:underline"
          >
            {mode === 'login' ? 'Register' : 'Sign In'}
          </button>
        </p>
      </div>
    </div>
  );
};
