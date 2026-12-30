export type KB = { id: string; name: string; created_at: string };
export type Source = { id: string; kb_id: string; name: string; kind: string; url: string | null; status: string; stage: string; progress: number; error: string | null; chunk_count: number; created_at: string };
export type Citation = { id: string; source_id: string; name: string; page: number | null; section: string | null; text: string; kind: string; url: string | null };
export type Message = { id: string; role: 'user' | 'assistant'; content: string; status: 'complete' | 'interrupted' | 'error'; citations: Citation[]; created_at: string };
export type Conversation = { id: string; title: string; created_at: string; updated_at: string };
export type Detail = { id: string; title: string; messages: Message[] };
export type Preview = { source: Source; text: string; artifacts: { name: string; url: string; kind: string }[]; generated_descriptions: boolean; blocks?: { text: string; kind: string; page?: number | null; section?: string | null }[] };
export type Settings = { chat_model: string; embedding_model: string; jev_enabled: boolean; top_k: number; max_evidence: number; auto_title: boolean };
export type Readiness = { llamacpp: { ready: boolean; detail: string }; pgvector: { ready: boolean; detail: string }; d3_mini: { ready: boolean; detail: string }; ocr: { ready: boolean; detail: string }; settings: { chat_model: string; embedding_model: string; jev_enabled: boolean }; privacy: string };
export type AuthUser = { id: string; username: string; is_admin: boolean; must_change_password: boolean; created_at: string };
export type AdminUser = AuthUser & { kb_count: number; conversation_count: number; source_count: number };
export type AdminOverview = { legacy_sources: number; registration_open: boolean; self: AuthUser };
export class ApiError extends Error { constructor(public status: number, message: string) { super(message); } }
// A 401 on an ordinary request means the session ended (an expired cookie, a sign-out in another
// tab, or an administrator removing the account). The workspace is not usable until the person
// signs in again, so whoever owns the session state is told rather than left showing stale data.
let onUnauthorized: ((error: ApiError) => void) | null = null;
export function setUnauthorizedHandler(handler: ((error: ApiError) => void) | null) { onUnauthorized = handler; }
function unauthorized(error: ApiError) { onUnauthorized?.(error); }
export async function api<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`/api${path}`, { ...init, headers: { ...(init?.body && !(init.body instanceof FormData) ? { 'Content-Type': 'application/json' } : {}), ...init?.headers } });
  if (!response.ok) { const body = await response.json().catch(() => null); const error = new ApiError(response.status, typeof body?.detail === 'string' ? body.detail : `Request failed (${response.status})`); if (response.status === 401) unauthorized(error); throw error; }
  if (response.status === 204) return undefined as T;
  const text = await response.text(); return text ? JSON.parse(text) as T : undefined as T;
}
export const json = (method: string, body?: unknown): RequestInit => ({ method, ...(body === undefined ? {} : { body: JSON.stringify(body) }) });
export type StreamEvent = { event: string; data: unknown };
// Incremental line parser: handles UTF-8 chunk boundaries, CR/LF/CRLF, multiline data and comments.
export class SSEParser {
  private buffer = ''; private event = ''; private data: string[] = [];
  constructor(private emit: (event: StreamEvent) => void) {}
  private line(line: string) {
    if (!line) { if (this.data.length) { const raw = this.data.join('\n'); this.emit({ event: this.event || 'message', data: JSON.parse(raw) }); } this.event = ''; this.data = []; return; }
    if (line.startsWith(':')) return;
    const index = line.indexOf(':'); const field = index < 0 ? line : line.slice(0, index); let value = index < 0 ? '' : line.slice(index + 1); if (value.startsWith(' ')) value = value.slice(1);
    if (field === 'event') this.event = value; else if (field === 'data') this.data.push(value);
  }
  push(chunk: string, final = false) {
    this.buffer += chunk;
    while (true) { const i = this.buffer.search(/[\r\n]/); if (i < 0) break; if (!final && this.buffer[i] === '\r' && i === this.buffer.length - 1) break; const n = this.buffer[i] === '\r' && this.buffer[i + 1] === '\n' ? 2 : 1; const line = this.buffer.slice(0, i); this.buffer = this.buffer.slice(i + n); this.line(line); }
    if (final) { if (this.buffer) this.line(this.buffer); this.buffer = ''; this.line(''); }
  }
}
export async function streamChat(body: unknown, signal: AbortSignal, emit: (event: StreamEvent) => void) {
  const res = await fetch('/api/chat', { method: 'POST', headers: { 'Content-Type': 'application/json', Accept: 'text/event-stream' }, body: JSON.stringify(body), signal });
  if (!res.ok) { const error = await res.json().catch(() => null); const failure = new ApiError(res.status, typeof error?.detail === 'string' ? error.detail : `Chat failed (${res.status})`); if (res.status === 401) unauthorized(failure); throw failure; }
  if (!res.body || !res.headers.get('content-type')?.includes('text/event-stream')) throw new Error('Server did not return an event stream.');
  const reader = res.body.getReader(); const decoder = new TextDecoder(); const parser = new SSEParser(emit);
  try { while (true) { const { done, value } = await reader.read(); if (done) break; parser.push(decoder.decode(value, { stream: true })); } parser.push(decoder.decode(), true); } finally { reader.releaseLock(); }
}
export function safeUrl(url: string): string | undefined { try { const parsed = new URL(url, window.location.origin); return ['http:', 'https:'].includes(parsed.protocol) ? url : undefined; } catch { return undefined; } }
