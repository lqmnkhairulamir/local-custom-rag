import { afterEach, describe, expect, it, vi } from 'vitest';
import { api, ApiError, SSEParser, streamChat, safeUrl } from './api';
afterEach(() => vi.unstubAllGlobals());
describe('SSE incremental parser', () => {
  it('handles every split point, CRLF, comments and multiple events', () => {
    const raw = ': heartbeat\r\nevent: token\r\ndata: {"text":"héllo"}\r\n\r\nevent: complete\ndata: {"message_id":"1"}\n\n';
    for (let n = 0; n < raw.length; n++) { const values: unknown[] = []; const parser = new SSEParser(e => values.push(e)); parser.push(raw.slice(0, n)); parser.push(raw.slice(n), true); expect(values).toEqual([{ event: 'token', data: { text: 'héllo' } }, { event: 'complete', data: { message_id: '1' } }]); }
  });
  it('handles multiline data and final event without blank line', () => { const values: unknown[] = []; const p = new SSEParser(e => values.push(e)); p.push('event: citations\ndata: {\ndata: "citations": []\ndata: }', true); expect(values).toEqual([{ event: 'citations', data: { citations: [] } }]); });
  it('rejects malformed JSON rather than inventing content', () => { const p = new SSEParser(() => {}); expect(() => p.push('data: invalid\n\n')).toThrow(); });
  it('streams split UTF-8 bytes through fetch', async () => { const bytes = new TextEncoder().encode('event: token\ndata: {"text":"é"}\n\nevent: complete\ndata: {"message_id":"1"}\n\n'); vi.stubGlobal('fetch', vi.fn().mockResolvedValue(new Response(new ReadableStream({ start(c) { for (const byte of bytes) c.enqueue(new Uint8Array([byte])); c.close(); } }), { headers: { 'Content-Type': 'text/event-stream' } }))); const events: unknown[] = []; await streamChat({}, new AbortController().signal, e => events.push(e)); expect(events).toHaveLength(2); expect(events[0]).toEqual({ event: 'token', data: { text: 'é' } }); });
});
describe('API states', () => {
  it('uses /api and surfaces backend error details', async () => { const fetch = vi.fn().mockResolvedValue(new Response(JSON.stringify({ detail: 'Configure Ollama' }), { status: 503 })); vi.stubGlobal('fetch', fetch); await expect(api('/status')).rejects.toEqual(new ApiError(503, 'Configure Ollama')); expect(fetch.mock.calls[0][0]).toBe('/api/status'); });
  it('handles empty deletes', async () => { vi.stubGlobal('fetch', vi.fn().mockResolvedValue(new Response(null, { status: 204 }))); await expect(api('/sources/x', { method: 'DELETE' })).resolves.toBeUndefined(); });
  it('rejects unsafe source links', () => { expect(safeUrl('javascript:alert(1)')).toBeUndefined(); expect(safeUrl('data:text/html,evil')).toBeUndefined(); expect(safeUrl('/api/sources/a/original')).toBe('/api/sources/a/original'); });
});
