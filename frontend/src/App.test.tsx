import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import App from './App';
import { useTheme } from './theme';
beforeEach(() => localStorage.clear());
afterEach(() => { cleanup(); vi.unstubAllGlobals(); vi.restoreAllMocks(); });
const readiness = { llamacpp: { ready: true, detail: 'Local' }, pgvector: { ready: true, detail: 'Connected' }, d3_mini: { ready: false, detail: 'Not configured' }, ocr: { ready: false, detail: 'Unavailable' }, settings: {}, privacy: 'Provider privacy policy' };
const configured = { chat_model: 'test-model', embedding_model: 'embedding', jev_enabled: true, top_k: 5, max_evidence: 8 };
const response = (body: unknown, status = 200) => new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } });
const account = { id: 'u1', username: 'tester', is_admin: false, must_change_password: false, created_at: '2024-01-01T00:00:00Z' };
const adminAccount = { ...account, id: 'admin', username: 'root', is_admin: true };
// The workspace is behind a session, so an unmatched request is answered as a signed-in account.
// Tests that need the signed-out state answer /api/auth/me with 401 themselves.
function mockApi(handler: (path: string, init?: RequestInit) => Response | undefined) { const fetch = vi.fn().mockImplementation((path: string, init?: RequestInit) => Promise.resolve(handler(path, init) || response(path === '/api/status' ? readiness : path === '/api/settings' ? configured : path === '/api/auth/me' ? { user: account } : []))); vi.stubGlobal('fetch', fetch); return fetch; }
function ThemeHarness() { const [theme, setTheme] = useTheme(); return <button onClick={() => setTheme('dark')}>{theme}</button>; }
describe('theme', () => {
  it('switches a system-dark appearance to light on the first toolbar click', async () => { vi.spyOn(window, 'matchMedia').mockReturnValue({ matches: true, addEventListener: vi.fn(), removeEventListener: vi.fn() } as unknown as MediaQueryList); mockApi(() => undefined); render(<App/>); await screen.findByText('test-model'); expect(document.documentElement.dataset.theme).toBe('dark'); fireEvent.click(screen.getByRole('button', { name: 'Change appearance' })); await waitFor(() => expect(document.documentElement.dataset.theme).toBe('light')); expect(localStorage.getItem('atlas-theme')).toBe('light'); });
  it('defaults to system and persists explicit selection', async () => { render(<ThemeHarness/>); expect(screen.getByRole('button')).toHaveTextContent('system'); fireEvent.click(screen.getByRole('button')); await waitFor(() => expect(document.documentElement.dataset.theme).toBe('dark')); expect(localStorage.getItem('atlas-theme')).toBe('dark'); });
  it('restores saved light preference', () => { localStorage.setItem('atlas-theme', 'light'); render(<ThemeHarness/>); expect(screen.getByRole('button')).toHaveTextContent('light'); expect(document.documentElement.dataset.theme).toBe('light'); });
});
describe('chat and evidence states', () => {
  it('does not send while settings are missing', async () => { const fetch = mockApi(path => path === '/api/settings' ? response({ detail: 'Settings unavailable' }, 503) : undefined); render(<App/>); await screen.findByRole('alert'); fireEvent.change(screen.getByRole('textbox', { name: 'Message' }), { target: { value: 'hello' } }); expect(screen.getByRole('button', { name: 'Send message' })).toBeDisabled(); fireEvent.keyDown(screen.getByRole('textbox', { name: 'Message' }), { key: 'Enter' }); expect(fetch.mock.calls.some(([path]) => path === '/api/chat')).toBe(false); });
  it('creates a conversation, streams and refreshes persisted history', async () => { const fetch = mockApi((path, init) => { if (path === '/api/conversations' && init?.method === 'POST') return response({ id: 'c1', title: 'Question' }); if (path === '/api/chat') return new Response(new ReadableStream({ start(c) { c.enqueue(new TextEncoder().encode('event: token\ndata: {"text":"Streamed answer"}\n\nevent: complete\ndata: {"message_id":"a1"}\n\n')); c.close(); } }), { headers: { 'Content-Type': 'text/event-stream' } }); if (path === '/api/conversations/c1') return response({ id: 'c1', title: 'Question', messages: [{ id: 'a1', role: 'assistant', content: 'Saved answer', status: 'complete', citations: [] }] }); return undefined; }); render(<App/>); await screen.findByText('test-model'); fireEvent.change(screen.getByRole('textbox', { name: 'Message' }), { target: { value: 'Question' } }); fireEvent.click(screen.getByRole('button', { name: 'Send message' })); expect(await screen.findByText('Saved answer')).toBeInTheDocument(); const call = fetch.mock.calls.find(([path]) => path === '/api/chat'); expect(JSON.parse(call?.[1]?.body as string)).toEqual({ conversation_id: 'c1', message: 'Question', kb_ids: [], jev_enabled: true }); });
  it('shows explicit unavailable evidence when a cited source was deleted', async () => { mockApi(path => { if (path === '/api/conversations') return response([{ id: 'c1', title: 'Evidence conversation' }]); if (path === '/api/conversations/c1') return response({ id: 'c1', title: 'Evidence conversation', messages: [{ id: 'a1', role: 'assistant', content: 'Answer [S1]', status: 'complete', citations: [{ id: 'S1', source_id: 'gone', name: 'Deleted source', text: 'Excerpt', kind: 'pdf', page: 2 }] }] }); if (path === '/api/sources/gone/preview') return response({ detail: 'Not found' }, 404); return undefined; }); render(<App/>); fireEvent.click(await screen.findByRole('button', { name: 'Evidence conversation' })); fireEvent.click(await screen.findByRole('button', { name: 'S1' })); const dialog = await screen.findByRole('dialog', { name: 'Source evidence' }); expect(await within(dialog).findByRole('alert')).toHaveTextContent('This source is unavailable'); expect(within(dialog).queryByText('Open original ↗')).not.toBeInTheDocument(); fireEvent.keyDown(document, { key: 'Escape' }); expect(screen.queryByRole('dialog')).not.toBeInTheDocument(); });
});
describe('conversation renaming', () => {
  const conversation = (title: string) => ({ id: 'c1', title, created_at: '2024-01-01T00:00:00Z', updated_at: '2024-01-01T00:00:00Z' });
  it('renames a saved conversation from the sidebar and saves the trimmed title once', async () => {
    const fetch = mockApi((path, init) => {
      if (path === '/api/conversations' && !init?.method) return response([conversation('Old title')]);
      if (path === '/api/conversations/c1' && init?.method === 'PATCH') return response(conversation('New title'));
      return undefined;
    });
    render(<App/>);
    fireEvent.click(await screen.findByRole('button', { name: 'Rename Old title' }));
    const input = screen.getByRole('textbox', { name: 'Rename Old title' });
    fireEvent.change(input, { target: { value: '  New title  ' } });
    fireEvent.submit(input.closest('form')!);
    await waitFor(() => expect(screen.getByRole('button', { name: 'Rename New title' })).toBeInTheDocument());
    const patches = fetch.mock.calls.filter(([path, init]) => path === '/api/conversations/c1' && init?.method === 'PATCH');
    expect(patches).toHaveLength(1);
    expect(JSON.parse(patches[0][1].body as string)).toEqual({ title: 'New title' });
    expect(screen.queryByRole('textbox', { name: 'Rename Old title' })).not.toBeInTheDocument();
    expect(screen.getByText('New title')).toBeInTheDocument();
  });
  it('cancels with Escape without saving', async () => {
    const fetch = mockApi((path, init) => {
      if (path === '/api/conversations' && !init?.method) return response([conversation('Keep me')]);
      return undefined;
    });
    render(<App/>);
    fireEvent.click(await screen.findByRole('button', { name: 'Rename Keep me' }));
    const input = screen.getByRole('textbox', { name: 'Rename Keep me' });
    fireEvent.change(input, { target: { value: 'Discarded' } });
    fireEvent.keyDown(input, { key: 'Escape' });
    await waitFor(() => expect(screen.queryByRole('textbox', { name: 'Rename Keep me' })).not.toBeInTheDocument());
    expect(screen.getByText('Keep me')).toBeInTheDocument();
    expect(fetch.mock.calls.some(([, init]) => init?.method === 'PATCH')).toBe(false);
  });
  it('keeps the old title and reports the error when saving fails', async () => {
    mockApi((path, init) => {
      if (path === '/api/conversations' && !init?.method) return response([conversation('Original')]);
      if (path === '/api/conversations/c1' && init?.method === 'PATCH') return response({ detail: 'Conversation unavailable.' }, 404);
      return undefined;
    });
    render(<App/>);
    fireEvent.click(await screen.findByRole('button', { name: 'Rename Original' }));
    const input = screen.getByRole('textbox', { name: 'Rename Original' });
    fireEvent.change(input, { target: { value: 'Rejected' } });
    fireEvent.submit(input.closest('form')!);
    expect(await screen.findByRole('alert')).toHaveTextContent('Conversation unavailable.');
    expect(await screen.findByRole('button', { name: 'Rename Original' })).toBeInTheDocument();
    expect(screen.queryByText('Rejected')).not.toBeInTheDocument();
  });
});
describe('automatic conversation titles', () => {
  it('names the conversation from the first turn without leaving the placeholder', async () => {
    let titledConversation = false;
    let saved = false;
    const fetch = mockApi((path, init) => {
      if (path === '/api/conversations' && init?.method === 'POST') return response({ id: 'c1', title: 'New conversation', created_at: 'x', updated_at: 'x' });
      // The event saves the title before the end-of-stream list refresh reads it, so that
      // refresh already carries the new name; a request that raced ahead of the save would
      // still carry the placeholder.
      if (path === '/api/conversations') return response(saved ? [{ id: 'c1', title: titledConversation ? 'Office hours' : 'New conversation', created_at: 'x', updated_at: 'x' }] : []);
      if (path === '/api/chat') { saved = true; return new Response(`event: token\ndata: ${JSON.stringify({ text: 'Answer [S1]' })}\n\nevent: title\ndata: ${JSON.stringify({ conversation_id: 'c1', title: 'Office hours' })}\n\nevent: complete\ndata: {"message_id":"a1"}\n\n`, { headers: { 'Content-Type': 'text/event-stream' } }); }
      if (path === '/api/conversations/c1') return response({ id: 'c1', title: titledConversation ? 'Office hours' : 'New conversation', messages: [{ id: 'a1', role: 'assistant', content: 'Answer [S1]', status: 'complete', citations: [] }] });
      return undefined;
    });
    render(<App/>);
    await screen.findByText('test-model');
    fireEvent.change(screen.getByRole('textbox', { name: 'Message' }), { target: { value: 'What are the office hours?' } });
    fireEvent.click(screen.getByRole('button', { name: 'Send message' }));
    await waitFor(() => expect(screen.getByRole('button', { name: 'Rename Office hours' })).toBeInTheDocument());
    // The same title reaches both the sidebar entry and the breadcrumb.
    expect(screen.getAllByText('Office hours')).toHaveLength(2);
    // Only the permanent new-chat button still carries the placeholder wording.
    expect(screen.getAllByText('New conversation')).toHaveLength(1);
    titledConversation = true;
  });
  it('falls back to the stored title when an older server sends no title text', async () => {
    let saved = false;
    mockApi((path, init) => {
      if (path === '/api/conversations' && init?.method === 'POST') return response({ id: 'c2', title: 'New conversation', created_at: 'x', updated_at: 'x' });
      if (path === '/api/conversations') return response(saved ? [{ id: 'c2', title: 'My own title', created_at: 'x', updated_at: 'x' }] : []);
      if (path === '/api/chat') { saved = true; return new Response('event: title\ndata: {"conversation_id":"c2"}\n\nevent: complete\ndata: {"message_id":"a2"}\n\n', { headers: { 'Content-Type': 'text/event-stream' } }); }
      if (path === '/api/conversations/c2') return response({ id: 'c2', title: 'New conversation', messages: [] });
      return undefined;
    });
    render(<App/>);
    await screen.findByText('test-model');
    fireEvent.change(screen.getByRole('textbox', { name: 'Message' }), { target: { value: 'Hello' } });
    fireEvent.click(screen.getByRole('button', { name: 'Send message' }));
    await waitFor(() => expect(screen.getByRole('button', { name: 'Rename My own title' })).toBeInTheDocument());
  });
});
describe('multi-library retrieval', () => {
  it('sends every selected library and shows citations from more than one', async () => {
    const libraries = [{ id: 'kb1', name: 'Opening roster', created_at: 'x' }, { id: 'kb2', name: 'Closing roster', created_at: 'x' }];
    const citations = [
      { id: 'S1', source_id: 's1', name: 'opening.md', page: 1, section: null, text: 'opens 9am', kind: 'text', url: null },
      { id: 'S2', source_id: 's2', name: 'closing.md', page: 1, section: null, text: 'closes 6pm', kind: 'text', url: null },
    ];
    const answer = 'The reading room opens at 9 AM [S1] and closes at 6 PM [S2].';
    const fetch = mockApi((path, init) => {
      if (path === '/api/knowledge-bases' && !init?.method) return response(libraries);
      if (path === '/api/conversations' && init?.method === 'POST') return response({ id: 'c1', title: 'Hours' });
      if (path === '/api/chat') return new Response(`event: token\ndata: ${JSON.stringify({ text: answer })}\n\nevent: complete\ndata: {"message_id":"a1"}\n\n`, { headers: { 'Content-Type': 'text/event-stream' } });
      if (path === '/api/conversations/c1') return response({ id: 'c1', title: 'Hours', messages: [{ id: 'a1', role: 'assistant', content: answer, status: 'complete', citations }] });
      return undefined;
    });
    render(<App/>);
    await screen.findByText('test-model');
    const picker = screen.getByLabelText('Add knowledge base to context');
    fireEvent.change(picker, { target: { value: 'kb1' } });
    fireEvent.change(picker, { target: { value: 'kb2' } });
    expect(screen.getByText('Opening roster')).toBeInTheDocument();
    expect(screen.getByText('Closing roster')).toBeInTheDocument();
    fireEvent.change(screen.getByRole('textbox', { name: 'Message' }), { target: { value: 'What are the hours?' } });
    fireEvent.click(screen.getByRole('button', { name: 'Send message' }));
    expect(await screen.findByRole('button', { name: /S1 · opening\.md/ })).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /S2 · closing\.md/ })).toBeInTheDocument();
    const call = fetch.mock.calls.find(([path]) => path === '/api/chat');
    expect(JSON.parse(call?.[1]?.body as string)).toEqual({ conversation_id: 'c1', message: 'What are the hours?', kb_ids: ['kb1', 'kb2'], jev_enabled: true });
  });
});
describe('workspace API states', () => {
  it('asks for sign-in instead of the workspace when nothing can be reached', async () => { vi.stubGlobal('fetch', vi.fn().mockRejectedValue(new Error('Backend offline'))); render(<App/>); expect(await screen.findByRole('button', { name: 'Sign in' })).toBeInTheDocument(); expect(screen.getByRole('textbox', { name: 'Username' })).toBeInTheDocument(); expect(screen.queryByRole('button', { name: 'Knowledge library' })).not.toBeInTheDocument(); });
  it('renders actual provider readiness and empty real data', async () => { vi.stubGlobal('fetch', vi.fn().mockImplementation((path: string) => { const body = path.endsWith('/auth/me') ? { user: account } : path.endsWith('/status') ? { llamacpp: { ready: true, detail: 'Local' }, pgvector: { ready: true, detail: 'Connected' }, d3_mini: { ready: false, detail: 'Not configured' }, ocr: { ready: false, detail: 'Unavailable' }, settings: {}, privacy: 'Local-first' } : path.endsWith('/settings') ? { chat_model: 'actual-model', embedding_model: 'embedding', jev_enabled: false, top_k: 5, max_evidence: 8 } : []; return Promise.resolve(new Response(JSON.stringify(body))); })); render(<App/>); expect(await screen.findByText('Core providers ready')).toBeInTheDocument(); expect(screen.getByText('actual-model')).toBeInTheDocument(); expect(screen.queryByText('Review setup')).not.toBeInTheDocument(); });
});

describe('Jev relevance reranking delivery', () => {
  it('shows reranking progress and streams tokens directly', async () => {
    let channel: ReadableStreamDefaultController<Uint8Array> | undefined;
    const answer = 'Answer streamed after reranking.';
    mockApi((path, init) => {
      if (path === '/api/conversations' && init?.method === 'POST') return response({ id: 'reranked', title: 'Question' });
      if (path === '/api/chat') return new Response(new ReadableStream<Uint8Array>({ start(c) {
        channel = c;
        c.enqueue(new TextEncoder().encode('event: status\ndata: {"message":"Jev reranking 4 passages"}\n\n'));
      } }), { headers: { 'Content-Type': 'text/event-stream' } });
      if (path === '/api/conversations/reranked') return response({ id: 'reranked', title: 'Question', messages: [{ id: 'a1', role: 'assistant', content: answer, status: 'complete', citations: [] }] });
      return undefined;
    });
    render(<App/>);
    await screen.findByText('test-model');
    fireEvent.change(screen.getByRole('textbox', { name: 'Message' }), { target: { value: 'Question' } });
    fireEvent.click(screen.getByRole('button', { name: 'Send message' }));
    expect(await screen.findByText('Jev reranking 4 passages')).toBeInTheDocument();
    expect(screen.queryByText(answer)).not.toBeInTheDocument();
    await act(async () => {
      channel!.enqueue(new TextEncoder().encode(`event: token\ndata: ${JSON.stringify({ text: answer })}\n\nevent: complete\ndata: {"message_id":"a1"}\n\n`));
      channel!.close();
    });
    expect(await screen.findByText(answer)).toBeInTheDocument();
    await waitFor(() => expect(screen.queryByText('Jev reranking 4 passages')).not.toBeInTheDocument());
  });

  it('displays the insufficient-evidence abstention without source citations', async () => {
    const answer = 'I do not have sufficient relevant evidence in the selected sources to answer this question.';
    mockApi((path, init) => {
      if (path === '/api/conversations' && init?.method === 'POST') return response({ id: 'abstained', title: 'Question' });
      if (path === '/api/chat') return new Response(`event: status\ndata: {"message":"Jev reranking 2 passages"}\n\nevent: token\ndata: ${JSON.stringify({ text: answer })}\n\nevent: complete\ndata: {"message_id":"a2"}\n\n`, { headers: { 'Content-Type': 'text/event-stream' } });
      if (path === '/api/conversations/abstained') return response({ id: 'abstained', title: 'Question', messages: [{ id: 'a2', role: 'assistant', content: answer, status: 'complete', citations: [] }] });
      return undefined;
    });
    render(<App/>);
    await screen.findByText('test-model');
    fireEvent.change(screen.getByRole('textbox', { name: 'Message' }), { target: { value: 'Question' } });
    fireEvent.click(screen.getByRole('button', { name: 'Send message' }));
    await waitFor(() => expect(screen.getByText(answer)).toBeInTheDocument());
    await waitFor(() => expect(screen.queryByRole('button', { name: 'Stop generating' })).not.toBeInTheDocument());
    expect(screen.getByText(answer)).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'S1' })).not.toBeInTheDocument();
  });
});
describe('indexing progress resilience', () => {
  // A gateway hiccup while indexing is not a job failure: the server keeps working.
  const kbList = [{ id: 'kb1', name: 'Library', created_at: '2024-01-01T00:00:00Z' }];
  const active = { id: 'job1', kb_id: 'kb1', name: 'book.pdf', kind: 'pdf', url: null, status: 'processing', stage: 'embedding', progress: 60, error: null, chunk_count: 3, created_at: '2024-01-01T00:00:00Z' };
  const finished = { ...active, status: 'ready', stage: 'complete', progress: 100 };
  function setup() {
    const state: { fails: number; calls: number; poll: () => Response } = { fails: 0, calls: 0, poll: () => response(active) };
    state.poll = () => { state.calls += 1; if (state.calls <= state.fails) return response({ detail: 'Bad gateway' }, 502); return response(active); };
    mockApi(path => {
      if (path === '/api/knowledge-bases') return response(kbList);
      if (path.startsWith('/api/sources?')) return response({ items: [active], total: 1 });
      if (path === '/api/sources/job1') return state.poll();
      return undefined;
    });
    return state;
  }
  async function openLibrary() {
    await act(async () => { await vi.advanceTimersByTimeAsync(0); });
    fireEvent.click(screen.getByRole('button', { name: /Knowledge library/ }));
    await act(async () => { await vi.advanceTimersByTimeAsync(0); });
  }
  beforeEach(() => { vi.useFakeTimers(); });
  afterEach(() => { vi.useRealTimers(); });
  it('does not report a fatal error for a single failed progress poll', async () => {
    const state = setup();
    state.fails = 1;
    render(<App/>);
    await openLibrary();
    expect(screen.getByText(/book\.pdf/)).toBeInTheDocument();
    await act(async () => { await vi.advanceTimersByTimeAsync(3200); });
    expect(state.calls).toBe(1);
    // The old behaviour surfaced `Request failed (502)` here and looked like a broken index.
    expect(screen.queryByText(/Request failed/)).not.toBeInTheDocument();
    expect(screen.queryByText(/Lost contact/)).not.toBeInTheDocument();
    expect(screen.getByText(/book\.pdf/)).toBeInTheDocument();
    await act(async () => { await vi.advanceTimersByTimeAsync(3200); });
    expect(screen.queryByText(/Lost contact/)).not.toBeInTheDocument();
  });
  it('warns after sustained loss of contact and clears the warning on recovery', async () => {
    const state = setup();
    state.fails = 99;
    render(<App/>);
    await openLibrary();
    await act(async () => { await vi.advanceTimersByTimeAsync(3200); });
    expect(screen.queryByText(/Lost contact/)).not.toBeInTheDocument();
    await act(async () => { await vi.advanceTimersByTimeAsync(3200); });
    expect(screen.queryByText(/Lost contact/)).not.toBeInTheDocument();
    await act(async () => { await vi.advanceTimersByTimeAsync(3200); });
    expect(screen.getByText(/Lost contact with the server\. Indexing continues/)).toBeInTheDocument();
    expect(screen.queryByText(/Request failed/)).not.toBeInTheDocument();
    // Recovery clears it without the user touching anything.
    state.fails = 0;
    await act(async () => { await vi.advanceTimersByTimeAsync(3200); });
    expect(screen.queryByText(/Lost contact/)).not.toBeInTheDocument();
  });
  it('still surfaces a real failure from an explicit action', async () => {
    mockApi(path => {
      if (path === '/api/knowledge-bases') return response(kbList);
      if (path.startsWith('/api/sources?')) return response({ items: [finished], total: 1 });
      if (path === '/api/sources/job1/reindex') return response({ detail: 'Job is already active.' }, 409);
      return undefined;
    });
    render(<App/>);
    await openLibrary();
    fireEvent.click(screen.getByRole('button', { name: 'reindex' }));
    await act(async () => { await vi.advanceTimersByTimeAsync(0); });
    expect(screen.getByRole('alert')).toHaveTextContent('Job is already active.');
  });
});

describe('accounts', () => {
  const signedOut = (path: string) => path === '/api/auth/me' ? response({ detail: 'Sign in to continue.' }, 401) : undefined;
  it('asks for sign-in when there is no session', async () => {
    mockApi(signedOut);
    render(<App/>);
    expect(await screen.findByRole('heading', { name: 'Sign in to your workspace' })).toBeInTheDocument();
    expect(screen.getByRole('textbox', { name: 'Username' })).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Knowledge library' })).not.toBeInTheDocument();
  });
  it('signs in and then loads the account workspace', async () => {
    let session = false;
    const fetch = mockApi((path, init) => {
      if (path === '/api/auth/me') return session ? response({ user: account }) : response({ detail: 'Sign in to continue.' }, 401);
      if (path === '/api/auth/login' && init?.method === 'POST') { session = true; return response({ user: account }); }
      return undefined;
    });
    render(<App/>);
    await screen.findByRole('heading', { name: 'Sign in to your workspace' });
    fireEvent.change(screen.getByRole('textbox', { name: 'Username' }), { target: { value: 'tester' } });
    fireEvent.change(screen.getByLabelText('Password'), { target: { value: 'CorrectHorse1' } });
    fireEvent.click(screen.getByRole('button', { name: 'Sign in' }));
    expect(await screen.findByRole('button', { name: /Knowledge library/ })).toBeInTheDocument();
    const call = fetch.mock.calls.find(([path]) => path === '/api/auth/login');
    expect(JSON.parse(call?.[1]?.body as string)).toEqual({ username: 'tester', password: 'CorrectHorse1' });
  });
  it('reports a rejected sign-in without leaving the login screen', async () => {
    mockApi(path => path === '/api/auth/me' ? response({ detail: 'Sign in to continue.' }, 401) : path === '/api/auth/login' ? response({ detail: 'Invalid username or password.' }, 401) : undefined);
    render(<App/>);
    await screen.findByRole('heading', { name: 'Sign in to your workspace' });
    fireEvent.change(screen.getByRole('textbox', { name: 'Username' }), { target: { value: 'tester' } });
    fireEvent.change(screen.getByLabelText('Password'), { target: { value: 'wrong' } });
    fireEvent.click(screen.getByRole('button', { name: 'Sign in' }));
    expect(await screen.findByRole('alert')).toHaveTextContent('Invalid username or password.');
    expect(screen.getByRole('heading', { name: 'Sign in to your workspace' })).toBeInTheDocument();
  });
  it('registers with a confirmation field and mirrors the password policy', async () => {
    const fetch = mockApi(signedOut);
    render(<App/>);
    await screen.findByRole('heading', { name: 'Sign in to your workspace' });
    fireEvent.click(screen.getByRole('button', { name: 'Create an account' }));
    expect(screen.getByRole('heading', { name: 'Create your workspace' })).toBeInTheDocument();
    fireEvent.change(screen.getByRole('textbox', { name: 'Username' }), { target: { value: 'newcomer' } });
    fireEvent.change(screen.getByLabelText('Password'), { target: { value: 'alllowercase' } });
    fireEvent.change(screen.getByLabelText('Confirm password'), { target: { value: 'alllowercase' } });
    fireEvent.click(screen.getByRole('button', { name: 'Create account' }));
    expect(await screen.findByRole('alert')).toHaveTextContent('at least two of: lowercase, uppercase, digits, symbols');
    // A weak password is never sent to the server.
    expect(fetch.mock.calls.some(([path]) => path === '/api/auth/register')).toBe(false);
  });
  it('returns to sign-in with an explanation when the session ends mid-use', async () => {
    const fetch = mockApi(path => path === '/api/knowledge-bases' ? response({ detail: 'Sign in to continue.' }, 401) : undefined);
    render(<App/>);
    expect(await screen.findByRole('heading', { name: 'Sign in to your workspace' })).toBeInTheDocument();
    expect(screen.getByRole('alert')).toHaveTextContent('Your session ended');
    expect(fetch.mock.calls.some(([path]) => path === '/api/knowledge-bases')).toBe(true);
  });
  it('forces a password change when the account needs one', async () => {
    mockApi(path => path === '/api/auth/me' ? response({ user: { ...account, must_change_password: true } }) : path === '/api/conversations' ? response({ detail: 'Password change required.', password_change_required: true }, 403) : undefined);
    render(<App/>);
    expect(await screen.findByRole('heading', { name: 'Choose a new password' })).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /Knowledge library/ })).not.toBeInTheDocument();
  });
  it('hides the account console from ordinary users', async () => {
    mockApi(() => undefined);
    render(<App/>);
    await screen.findByText('test-model');
    expect(screen.getByText('tester')).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /User accounts/ })).not.toBeInTheDocument();
  });
  it('signs out from the sidebar', async () => {
    const fetch = mockApi(path => path === '/api/auth/logout' ? new Response(null, { status: 204 }) : undefined);
    render(<App/>);
    await screen.findByText('test-model');
    fireEvent.click(screen.getByRole('button', { name: 'Sign out' }));
    expect(await screen.findByRole('heading', { name: 'Sign in to your workspace' })).toBeInTheDocument();
    expect(fetch.mock.calls.some(([path]) => path === '/api/auth/logout')).toBe(true);
  });
  it('lets an administrator list and remove a user', async () => {
    const roster = [adminAccount, { ...account, kb_count: 2, source_count: 3, conversation_count: 1 }];
    const fetch = mockApi(path => {
      if (path === '/api/auth/me') return response({ user: adminAccount });
      if (path === '/api/admin/users') return response(roster);
      if (path === '/api/admin/overview') return response({ legacy_sources: 0, registration_open: true, self: adminAccount });
      if (path === `/api/admin/users/${account.id}`) return response({ ok: true, sources_pending_cleanup: 3 }, 202);
      return undefined;
    });
    render(<App/>);
    await screen.findByText('test-model');
    fireEvent.click(screen.getByRole('button', { name: /User accounts/ }));
    expect(await screen.findByRole('dialog', { name: 'User accounts' })).toBeInTheDocument();
    expect(await screen.findByText('tester')).toBeInTheDocument();
    expect(screen.getByText(/3 sources · 1 conversation/)).toBeInTheDocument();
    // The administrator's own row keeps its Remove action disabled.
    const removals = screen.getAllByRole('button', { name: 'Remove' });
    expect(removals).toHaveLength(2);
    expect(removals[0]).toBeDisabled();
    vi.spyOn(window, 'confirm').mockReturnValue(true);
    fireEvent.click(removals[1]);
    expect(window.confirm).toHaveBeenCalled();
    expect(await screen.findByRole('status')).toHaveTextContent('tester was removed');
    expect(fetch.mock.calls.some(([path, init]) => path === `/api/admin/users/${account.id}` && init?.method === 'DELETE')).toBe(true);
  });
  it('shows retrieval settings read-only to an ordinary user', async () => {
    mockApi(() => undefined);
    render(<App/>);
    await screen.findByText('test-model');
    fireEvent.click(screen.getByRole('button', { name: /Settings & providers/ }));
    const dialog = await screen.findByRole('dialog', { name: 'Workspace settings' });
    expect(within(dialog).getByText(/Only an administrator can change them/)).toBeInTheDocument();
    expect(within(dialog).getByRole('checkbox')).toBeDisabled();
    expect(within(dialog).getByLabelText('Top K')).toBeDisabled();
    expect(within(dialog).getByLabelText('Top K')).toHaveValue(5);
    expect(within(dialog).getByLabelText('Maximum evidence')).toBeDisabled();
    expect(within(dialog).queryByRole('button', { name: 'Save settings' })).not.toBeInTheDocument();
  });
  it('lets an administrator save retrieval settings', async () => {
    const fetch = mockApi((path, init) => path === '/api/auth/me' ? response({ user: adminAccount }) : path === '/api/settings' && init?.method === 'PATCH' ? response({ ...configured, top_k: 9 }) : undefined);
    render(<App/>);
    await screen.findByText('test-model');
    fireEvent.click(screen.getByRole('button', { name: /Settings & providers/ }));
    const dialog = await screen.findByRole('dialog', { name: 'Workspace settings' });
    expect(within(dialog).queryByText(/Only an administrator can change them/)).not.toBeInTheDocument();
    fireEvent.change(within(dialog).getByLabelText('Top K'), { target: { value: '9' } });
    fireEvent.click(within(dialog).getByRole('button', { name: 'Save settings' }));
    expect(await within(dialog).findByRole('button', { name: 'Saved' })).toBeInTheDocument();
    const call = fetch.mock.calls.find(([path, init]) => path === '/api/settings' && init?.method === 'PATCH');
    expect(JSON.parse(call?.[1]?.body as string)).toEqual({ jev_enabled: true, top_k: 9, max_evidence: 8 });
  });
  it('reports sources that still need reindexing after the accounts migration', async () => {
    mockApi(path => path === '/api/auth/me' ? response({ user: adminAccount }) : path === '/api/admin/users' ? response([adminAccount]) : path === '/api/admin/overview' ? response({ legacy_sources: 4, registration_open: true, self: adminAccount }) : undefined);
    render(<App/>);
    await screen.findByText('test-model');
    fireEvent.click(screen.getByRole('button', { name: /User accounts/ }));
    expect(await screen.findByRole('status')).toHaveTextContent('4 of your own source(s) were indexed before per-account filtering existed');
  });
});
