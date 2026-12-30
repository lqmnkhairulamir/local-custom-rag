"""Offline main-contract tests for Jev relevance reranking and direct streaming.

Provider HTTP/schema tests live in test_provider_contract; these fakes deliberately
implement the approved rerank/stream contract. Jev no longer checks draft answers.
"""
import asyncio
import json
from types import SimpleNamespace

import pytest
from langchain_core.documents import Document

from app.config import SafeError
from app.auth import COOKIE_NAME, token_digest
from app.main import ChatInput
from test_core import FakeProviders, add_source, make_admin, setup, signed_in_user


EN_ABSTENTION = 'I do not have sufficient relevant evidence in the selected sources to answer this question.'
BM_ABSTENTION = 'Saya tidak mempunyai bukti berkaitan yang mencukupi dalam sumber yang dipilih untuk menjawab soalan ini.'


@pytest.fixture
def jev_setup(setup):
    cfg, providers, app, client = setup
    cfg.llama_decision_url = 'http://llama-decision:8080'
    cfg.cosine_floor = .2
    cfg.jev_thresholds['relevance_min'] = providers.relevance_min
    make_admin(app, client)  # Only administrators may change server-wide settings.
    # Every test chooses Jev explicitly; do not rely on a developer's environment.
    response = client.patch('/api/settings', json={
        'jev_enabled': False, 'top_k': 50, 'max_evidence': 12,
    })
    assert response.status_code == 200
    return cfg, providers, app, client


def ready_source(env):
    cfg, _, app, client = env
    # Seeded rows belong to the signed-in account, exactly as the API would create them.
    row = add_source(app.state.db, cfg, user_id=signed_in_user(app.state.db, client)['id'])
    app.state.db.update_source(row['id'], active_revision=1, status='ready')
    return app.state.db.source(row['id'])


def hit(row, text='Facts', cosine=.9, revision=1, page=3):
    return (Document(page_content=text, metadata={
        'source_id': row['id'], 'revision': revision, 'name': 'test.md',
        'kind': 'text', 'page': page, 'section': 'Heading', 'url': None,
    }), cosine)


def conversation(env):
    return env[3].post('/api/conversations', json={}).json()['id']


def body_for(row, conversation_id, message='Question', enabled=True):
    return {'conversation_id': conversation_id, 'message': message,
            'kb_ids': [row['kb_id']], 'jev_enabled': enabled}


def parse_events(text):
    result = []
    for block in text.split('\n\n'):
        if not block.strip():
            continue
        lines = block.splitlines()
        name = next(line[7:] for line in lines if line.startswith('event: '))
        data = '\n'.join(line[6:] for line in lines if line.startswith('data: '))
        result.append((name, json.loads(data)))
    return result


def post_chat(env, body):
    response = env[3].post('/api/chat', json=body)
    assert response.status_code == 200
    return parse_events(response.text)


def saved_answer(env, conversation_id):
    response = env[3].get('/api/conversations/' + conversation_id)
    assert response.status_code == 200
    return response.json()['messages'][-1]


def tokens(events):
    return ''.join(data['text'] for name, data in events if name == 'token')


def final_citations(events):
    values = [data['citations'] for name, data in events if name == 'citations']
    return values[-1] if values else []


def assert_complete(events, saved):
    assert any(name == 'complete' for name, _ in events)
    assert not any(name == 'error' for name, _ in events)
    assert saved['status'] == 'complete'
    assert tokens(events) == saved['content']
    assert final_citations(events) == saved['citations']


def assert_unpublished_error(events, saved, draft):
    assert any(name == 'error' for name, _ in events)
    assert not any(name == 'complete' for name, _ in events)
    assert not any(name == 'token' for name, _ in events)
    assert not any(name == 'citations' and data['citations'] for name, data in events)
    assert draft not in tokens(events)
    assert saved['status'] == 'error'
    assert saved['content'] == ''
    assert saved['citations'] == []


def use_draft(providers, *chunks):
    async def generate(messages):
        providers.chat_calls.append(messages)
        for chunk in chunks:
            yield SimpleNamespace(content=chunk)
    providers.astream = generate


async def direct_stream(env, body, disconnected=None):
    """Obtain the real endpoint iterator without TestClient's SSE buffering."""
    async def connected():
        return False
    endpoint = next(route.endpoint for route in env[2].routes
                    if getattr(route, 'path', None) == '/api/chat')
    # Calling the endpoint directly bypasses the middleware that resolves the session, so the
    # authenticated identity it would have attached is attached here.
    token = env[3].cookies.get(COOKIE_NAME)
    request = SimpleNamespace(is_disconnected=disconnected or connected,
                              state=SimpleNamespace(user=env[2].state.db.session_user(token_digest(token)),
                                                    token_hash=token_digest(token)))
    return await endpoint(ChatInput(**body), request)


async def test_fake_rerank_stable_and_configurable():
    providers = FakeProviders()
    docs = [Document(page_content=text) for text in ('first', 'second', 'winner')]
    providers.relevance['winner'] = .99
    candidates = list(zip(docs, (.8, .7, .3)))
    ranked = await providers.rerank('query', candidates)
    assert [doc.page_content for doc, _, _ in ranked] == ['winner', 'first', 'second']
    assert [score for _, _, score in ranked] == [.99, .9, .9]
    assert providers.rerank_calls == [('query', candidates)]
    # A leftover answer-check call must fail loudly rather than silently pass.
    with pytest.raises(AssertionError):
        await providers.check_answer('query', [], 'draft')


def test_rerank_all_valid_candidates_before_max12_slice(jev_setup):
    env = jev_setup
    cfg, providers, app, _ = env
    row = ready_source(env)
    cfg.cosine_floor = .2
    # Retrieval order/cosine is not Jev order. The best passage is after 12 hits.
    candidates = [hit(row, f'Tied passage {i}', .95 - i * .01) for i in range(14)]
    later = hit(row, 'Later highly relevant passage', .21)
    irrelevant = hit(row, 'Semantically irrelevant passage', .9)
    providers.relevance.update({doc.page_content: .8 for doc, _ in candidates})
    providers.relevance[later[0].page_content] = .99
    providers.relevance[irrelevant[0].page_content] = .01
    deleted = ready_source(env)
    app.state.db.update_source(deleted['id'], deleted=1)
    providers.hits = candidates + [later, irrelevant, hit(row, 'Below cosine floor', .19),
                                  hit(row, 'Old revision', .99, revision=2),
                                  hit(deleted, 'Deleted source', .99)]
    use_draft(providers, 'Grounded ' + ' '.join(f'[S{i}]' for i in range(1, 13)))
    cid = conversation(env)
    events = post_chat(env, body_for(row, cid))
    saved = saved_answer(env, cid)
    assert_complete(events, saved)
    assert len(providers.rerank_calls) == 1
    _, submitted = providers.rerank_calls[0]
    assert submitted == candidates + [later, irrelevant]
    assert [item['text'] for item in saved['citations']] == [later[0].page_content] + [
        doc.page_content for doc, _ in candidates[:11]]
    assert [item['id'] for item in saved['citations']] == [f'S{i}' for i in range(1, 13)]
    assert 'Semantically irrelevant passage' not in str(providers.chat_calls)


def test_rerank_query_carries_bounded_history_and_selected_citation_schema(jev_setup):
    env = jev_setup
    _, providers, app, _ = env
    row = ready_source(env)
    providers.hits = [hit(row, 'First fact'), hit(row, 'Second fact', page=4)]
    use_draft(providers, 'Both [S1,', ' S2] agree. Unknown [S99]. Repeat [S2; S2].')
    cid = conversation(env)
    app.state.db.message(cid, 'user', 'Earlier user question')
    app.state.db.message(cid, 'assistant', 'Earlier answer')
    events = post_chat(env, body_for(row, cid, 'Current question'))
    saved = saved_answer(env, cid)
    assert_complete(events, saved)
    assert 'Earlier user question' in providers.rerank_calls[0][0]
    assert providers.rerank_calls[0][0].endswith('Current question')
    assert saved['content'] == 'Both [S1, S2] agree. Unknown [unverified citation]. Repeat [S2].'
    assert [item['id'] for item in saved['citations']] == ['S1', 'S2']
    assert all(set(item) == {'id', 'source_id', 'name', 'page', 'section', 'text', 'kind', 'url'}
               for item in saved['citations'])
    assert saved['citations'][0] == {'id': 'S1', 'source_id': row['id'], 'name': 'test.md',
                                     'page': 3, 'section': 'Heading', 'text': 'First fact',
                                     'kind': 'text', 'url': None}


async def test_enabled_jev_streams_and_checkpoints_before_generation_finishes(jev_setup):
    env = jev_setup
    _, providers, app, _ = env
    row = ready_source(env)
    providers.hits = [hit(row)]
    providers.relevance['Facts'] = .9
    cid = conversation(env)
    finished = False

    async def generate(messages):
        nonlocal finished
        providers.chat_calls.append(messages)
        yield SimpleNamespace(content='First [S1]')
        finished = True
        yield SimpleNamespace(content=' then second.')
        yield SimpleNamespace(content=' Uncited [S9].')

    providers.astream = generate
    response = await direct_stream(env, body_for(row, cid))
    emitted = []
    first_token_observed = False
    async for event in response.body_iterator:
        batch = parse_events(event)
        emitted.extend(batch)
        if any(name == 'token' for name, _ in batch) and not first_token_observed:
            first_token_observed = True
            assert not finished
            assert tokens(emitted) == 'First [S1]'
            saved = app.state.db.one(
                "SELECT * FROM messages WHERE conversation_id=? AND role='assistant'", (cid,))
            assert saved['content'] == 'First [S1]'
            assert saved['status'] == 'streaming'
    assert finished and first_token_observed
    assert len(providers.rerank_calls) == 1
    assert [data['message'] for name, data in emitted if name == 'status'] == [
        'Retrieving grounded evidence', 'D3-Mini reranking 1 passages']
    saved = saved_answer(env, cid)
    assert_complete(emitted, saved)
    # Citations are announced up front and narrowed to those actually used at the end.
    citations_events = [data['citations'] for name, data in emitted if name == 'citations']
    assert [item['id'] for item in citations_events[0]] == ['S1']
    assert [item['id'] for item in citations_events[-1]] == ['S1']


@pytest.mark.parametrize('reason', ['no_hits', 'low_cosine', 'low_relevance'])
def test_no_evidence_skips_generation(jev_setup, reason):
    env = jev_setup
    cfg, providers, _, _ = env
    row = ready_source(env)
    cfg.cosine_floor = .2
    if reason == 'low_cosine':
        providers.hits = [hit(row, cosine=.1)]
    elif reason == 'low_relevance':
        providers.hits = [hit(row)]
        providers.relevance['Facts'] = .01
    cid = conversation(env)
    events = post_chat(env, body_for(row, cid))
    saved = saved_answer(env, cid)
    assert_complete(events, saved)
    assert saved['content'] == EN_ABSTENTION and saved['citations'] == []
    assert providers.chat_calls == []


def test_disabled_jev_streams_directly_without_rerank(jev_setup):
    env = jev_setup
    _, providers, _, _ = env
    row = ready_source(env)
    providers.hits = [hit(row)]
    # If the disabled path accidentally invokes Jev, fail even with a valid key.
    async def forbidden(*args):
        raise AssertionError('Jev must not run when explicitly disabled')
    providers.rerank = forbidden
    cid = conversation(env)
    events = post_chat(env, body_for(row, cid, enabled=False))
    saved = saved_answer(env, cid)
    assert_complete(events, saved)
    assert saved['content'] == 'Grounded answer [S1]'
    assert providers.rerank_calls == []
    assert len(providers.chat_calls) == 1


async def test_disabled_jev_emits_and_checkpoints_before_generation_finishes(jev_setup):
    env = jev_setup
    _, providers, app, _ = env
    row = ready_source(env)
    providers.hits = [hit(row)]
    cid = conversation(env)
    finished = False

    async def generate(messages):
        nonlocal finished
        providers.chat_calls.append(messages)
        yield SimpleNamespace(content='First [S1]')
        finished = True
        yield SimpleNamespace(content=' then second.')

    providers.astream = generate
    response = await direct_stream(env, body_for(row, cid, enabled=False))
    emitted = []
    first_token_observed = False
    async for event in response.body_iterator:
        batch = parse_events(event)
        emitted.extend(batch)
        if any(name == 'token' for name, _ in batch) and not first_token_observed:
            first_token_observed = True
            assert not finished
            assert tokens(emitted) == 'First [S1]'
            saved = app.state.db.one(
                "SELECT * FROM messages WHERE conversation_id=? AND role='assistant'", (cid,))
            assert saved['content'] == 'First [S1]'
            assert json.loads(saved['citations'])[0]['id'] == 'S1'
    assert finished and first_token_observed
    assert providers.rerank_calls == []
    assert_complete(emitted, saved_answer(env, cid))


def test_rerank_failure_never_publishes_partial_answer(jev_setup):
    env = jev_setup
    _, providers, _, _ = env
    row = ready_source(env)
    providers.hits = [hit(row)]
    cid = conversation(env)

    async def failed_rerank(query, candidates):
        providers.rerank_calls.append((query, candidates))
        raise SafeError('Jev evaluation failed; check server credentials or retry later.')

    providers.rerank = failed_rerank
    events = post_chat(env, body_for(row, cid))
    assert_unpublished_error(events, saved_answer(env, cid), 'Grounded answer [S1]')
    assert [data['message'] for name, data in events if name == 'error'] == [
        'Jev evaluation failed; check server credentials or retry later.']
    assert len(providers.rerank_calls) == 1 and providers.chat_calls == []
    # A failed rerank must not leave the per-conversation chat lock held.
    providers.rerank = FakeProviders.rerank.__get__(providers)
    providers.relevance['Facts'] = .9
    followup = post_chat(env, body_for(row, cid, 'Retry question'))
    assert_complete(followup, saved_answer(env, cid))


def test_missing_credentials_fail_before_any_rerank(jev_setup):
    env = jev_setup
    cfg, providers, _, _ = env
    row = ready_source(env)
    providers.hits = [hit(row)]
    cfg.llama_decision_url = ''
    cid = conversation(env)
    events = post_chat(env, body_for(row, cid))
    assert_unpublished_error(events, saved_answer(env, cid), 'Grounded answer [S1]')
    assert [data['message'] for name, data in events if name == 'error'] == [
        'D3-Mini is enabled but LLAMA_DECISION_URL is missing. Configure it or disable reranking.']
    assert providers.rerank_calls == []


@pytest.mark.parametrize('mutation', ['delete', 'reindex_started', 'new_active_revision'])
def test_source_change_before_generation_fails_without_answer(jev_setup, mutation):
    env = jev_setup
    _, providers, app, _ = env
    row = ready_source(env)
    providers.hits = [hit(row)]
    cid = conversation(env)

    async def changed_source_rerank(query, candidates):
        providers.rerank_calls.append((query, candidates))
        if mutation == 'delete':
            app.state.db.update_source(row['id'], deleted=1, active_revision=0, status='cancelled')
        elif mutation == 'reindex_started':
            app.state.db.update_source(row['id'], revision=2, status='queued')
        else:
            app.state.db.update_source(row['id'], revision=2, active_revision=2)
        await asyncio.sleep(0)
        return [(document, cosine, .9) for document, cosine in candidates]

    providers.rerank = changed_source_rerank
    events = post_chat(env, body_for(row, cid))
    assert len(providers.rerank_calls) == 1
    assert_unpublished_error(events, saved_answer(env, cid), 'Grounded answer [S1]')
    # Deletion is a convenient public check that the conversation lock released.
    assert env[3].delete('/api/conversations/' + cid).status_code == 200


async def test_disconnect_after_rerank_releases_chat_and_scheduler_locks(jev_setup):
    env = jev_setup
    _, providers, _, client = env
    row = ready_source(env)
    providers.hits = [hit(row)]
    providers.relevance['Facts'] = .9
    cid = conversation(env)
    reranked = False

    async def rerank(query, candidates):
        nonlocal reranked
        providers.rerank_calls.append((query, candidates))
        reranked = True
        await asyncio.sleep(0)
        return [(document, cosine, .9) for document, cosine in candidates]

    async def disconnected():
        return reranked

    providers.rerank = rerank
    response = await direct_stream(env, body_for(row, cid), disconnected)
    emitted = []
    async for event in response.body_iterator:
        emitted.extend(parse_events(event))
    assert reranked and providers.chat_calls == []
    assert not any(name == 'token' for name, _ in emitted)
    assert not any(name == 'citations' and data['citations'] for name, data in emitted)
    saved = saved_answer(env, cid)
    assert saved['status'] == 'interrupted'
    assert saved['content'] == '' and saved['citations'] == []
    assert client.delete('/api/conversations/' + cid).status_code == 200

    async def acquire_scheduler():
        async with providers.scheduler.slot(chat=True):
            pass
    await asyncio.wait_for(acquire_scheduler(), timeout=1)
