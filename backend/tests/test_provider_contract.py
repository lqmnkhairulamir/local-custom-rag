import json
from types import SimpleNamespace
import httpx
import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document

from app.config import Config, SafeError
from app.main import create_app
from app.providers import OCR_PROMPT, Providers
from tests.test_core import add_source, register, signed_in_user


def candidate(text, source_id='s1', cosine=0.5):
    return Document(page_content=text, metadata={'source_id': source_id}), cosine


class FakeDecisionTransport:
    def __init__(self):
        self.requests = []
        self.scores = {}
        self.handler = None

    def transport(self):
        def _handle(request: httpx.Request):
            body = json.loads(request.content.decode()) if request.content else None
            self.requests.append((str(request.url), dict(request.headers), body))
            if self.handler:
                return self.handler(request, body)
            state = body.get('state', {})
            questions = body.get('questions', {})
            answers = {}
            import re
            for key, q in questions.items():
                text = state.get(key, '')
                if not text:
                    m = re.search(r'"""\n(.*?)\n"""', q.get('instructions', ''), re.S)
                    text = m.group(1) if m else ''
                answers[key] = {'type': 'noul', 'noul': self.scores.get(text, 0.5)}
            return httpx.Response(200, json={
                'model': 'vllm-d3-mini',
                'answers': answers,
                'usage': {'input_tokens': 100, 'output_tokens': 0},
            })
        return httpx.MockTransport(_handle)


@pytest.fixture
def d3(monkeypatch):
    fake = FakeDecisionTransport()
    orig_client = httpx.AsyncClient

    def _patched_client(*args, **kwargs):
        kwargs['transport'] = fake.transport()
        return orig_client(*args, **kwargs)

    monkeypatch.setattr('app.providers.httpx.AsyncClient', _patched_client)
    monkeypatch.setattr('app.providers.asyncio.sleep', lambda *_args, **_kw: _noop_coro())
    cfg = Config(llama_decision_url='http://llama-decision:8080', decision_model='vllm-d3-mini', pgvector_dsn='')
    cfg.jev_thresholds = {'relevance_min': 0.45}
    fake.provider = Providers(cfg)
    return fake


async def _noop_coro():
    return None


async def test_rerank_scores_all_candidates_in_one_listwise_request_with_stable_ties(d3):
    d3.scores = {
        **{f'extra-{i}': 0.5 for i in range(10)},
        'low': 0.44, 'tie-a': 0.8, 'tie-b': 0.8, 'best': 0.95,
    }
    candidates = [
        *[candidate(f'extra-{i}', f'e{i}', 0.4) for i in range(10)],
        candidate('low', 'low', 0.9),
        candidate('tie-a', 'a', 0.6),
        candidate('tie-b', 'b', 0.7),
        candidate('best', 'best', 0.5),
    ]
    result = await d3.provider.rerank('Apakah?', candidates)
    assert len(d3.requests) == 1
    url, _headers, body = d3.requests[0]
    assert url == 'http://llama-decision:8080/v1/systemone'
    assert body['state']['query'] == 'Apakah?'
    assert 'rubric' in body['state']
    assert body['questions']['doc_0']['type'] == 'noul'
    assert [doc.metadata['source_id'] for doc, _, _ in result[:3]] == ['best', 'b', 'a']
    assert 'low' not in [doc.metadata['source_id'] for doc, _, _ in result]


async def test_rerank_empty_makes_no_request(d3):
    assert await d3.provider.rerank('query', []) == []
    assert d3.requests == []


async def test_rerank_orders_by_relevance_then_cosine_then_retrieval_order(d3):
    d3.scores = {'a': 0.8, 'b': 0.8, 'c': 0.8, 'top': 0.9}
    candidates = [candidate('a', 'first', 0.6), candidate('b', 'second', 0.6),
                  candidate('c', 'higher_cos', 0.9), candidate('top', 'top', 0.3)]
    result = await d3.provider.rerank('query', candidates)
    assert [doc.metadata['source_id'] for doc, _, _ in result] == ['top', 'higher_cos', 'first', 'second']


async def test_rerank_missing_url_fails_closed_without_request(d3):
    d3.provider.cfg.llama_decision_url = ''
    with pytest.raises(SafeError, match='LLAMA_DECISION_URL'):
        await d3.provider.rerank('query', [candidate('text')])
    assert d3.requests == []


async def test_rerank_malformed_or_error_responses_fail_closed(d3):
    d3.handler = lambda _req, _body: httpx.Response(503, text='backend-secret-trace')
    with pytest.raises(SafeError) as exc:
        await d3.provider.rerank('query', [candidate('text')])
    assert 'backend-secret-trace' not in str(exc.value)
    assert len(d3.requests) == 3  # 1 initial + 2 retries

    d3.requests.clear()
    d3.handler = lambda _req, _body: httpx.Response(200, json={'answers': {}})
    with pytest.raises(SafeError, match='incomplete'):
        await d3.provider.rerank('query', [candidate('text')])


async def test_judge_extraction_scores_and_validates(d3):
    d3.scores = {'readable page one': 0.91, 'garbled page two': 0.04}
    scores = await d3.provider.judge_extraction(['readable page one', 'garbled page two'])
    assert scores == [0.91, 0.04]
    assert len(d3.requests) == 1
    assert await d3.provider.judge_extraction([]) == []
    assert len(d3.requests) == 1


async def test_ocr_page_posts_gemma4_chat_completion_and_serializes(tmp_path, monkeypatch):
    requests = []

    class FakeClient:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url, json=None):
            requests.append((url, json, self.kwargs))
            return httpx.Response(200, json={'choices': [{'message': {'content': 'Transcribed page text'}}]})

    monkeypatch.setattr('app.providers.httpx.AsyncClient', FakeClient)
    provider = Providers(Config(llama_chat_url='http://llama-chat:8080', ocr_model='gemma-4-12b-it-qat'))
    page = tmp_path / 'page-1.png'
    page.write_bytes(b'png-bytes')
    text = await provider.ocr_page(page)
    assert text == 'Transcribed page text'
    url, body, kwargs = requests[0]
    assert url == 'http://llama-chat:8080/v1/chat/completions'
    assert body['model'] == 'gemma-4-12b-it-qat'
    assert body['chat_template_kwargs'] == {'enable_thinking': False}
    assert body['messages'][0]['content'][0] == {'type': 'text', 'text': OCR_PROMPT}
    assert body['messages'][0]['content'][1]['type'] == 'image_url'
    assert kwargs == {'timeout': 120, 'trust_env': False}


async def test_ocr_page_transport_failure_is_safe(tmp_path, monkeypatch):
    class FailingClient:
        def __init__(self, **_kw):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, _url, json=None):
            raise httpx.ConnectError('secret-internal-host')

    monkeypatch.setattr('app.providers.httpx.AsyncClient', FailingClient)
    provider = Providers(Config())
    page = tmp_path / 'page-1.png'
    page.write_bytes(b'png-bytes')
    with pytest.raises(SafeError) as exc:
        await provider.ocr_page(page)
    assert 'secret-internal-host' not in str(exc.value)


async def test_generate_title_stays_bounded_and_never_raises():
    provider = Providers(Config())

    class FakeTitler:
        def __init__(self, result):
            self.result = result
            self.calls = 0

        async def ainvoke(self, _messages):
            self.calls += 1
            if isinstance(self.result, Exception):
                raise self.result
            return SimpleNamespace(content=self.result)

    provider.titler = FakeTitler('Office Hours')
    assert await provider.generate_title('What are the office hours?', '9 AM.') == 'Office Hours'
    provider.titler = FakeTitler(httpx.ConnectError('secret'))
    assert await provider.generate_title('What are the office hours?') is None
    provider.cfg.auto_title = False
    assert await provider.generate_title('What are the office hours?') is None


async def test_status_reports_llamacpp_pgvector_d3mini_ocr(monkeypatch):
    provider = Providers(Config(pgvector_dsn='postgresql://u:p@localhost:5432/db'))

    async def _ok(_self, _url):
        return True

    monkeypatch.setattr(Providers, '_llama_ready', _ok)

    class FakeConn:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def execute(self, sql, params=None):
            return SimpleNamespace(fetchone=lambda: (1,))

    monkeypatch.setattr('app.providers.psycopg.connect', lambda *a, **kw: FakeConn())
    status = await provider.status()
    assert status['llamacpp']['ready'] is True
    assert status['pgvector']['ready'] is True
    assert status['d3_mini']['ready'] is True
    assert 'ocr' in status


async def test_pgvector_ensure_store_checks_dimensions(monkeypatch):
    executed = []

    class FakeConn:
        def __init__(self, existing_dim=None):
            self.existing_dim = existing_dim

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def execute(self, sql, params=None):
            executed.append(sql)
            if 'information_schema.tables' in sql:
                return SimpleNamespace(fetchone=lambda: (1,) if self.existing_dim else None)
            if 'format_type' in sql:
                return SimpleNamespace(fetchone=lambda: (f'vector({self.existing_dim})',))
            return SimpleNamespace(fetchone=lambda: None)

    monkeypatch.setattr('app.providers.psycopg.connect', lambda *a, **kw: FakeConn(existing_dim=None))
    p = Providers(Config(pgvector_dsn='postgresql://u:p@localhost:5432/db', collection='my_col'))
    await p.ensure_store(768)
    assert any('CREATE TABLE "my_col"' in s and 'vector(768)' in s for s in executed)

    monkeypatch.setattr('app.providers.psycopg.connect', lambda *a, **kw: FakeConn(existing_dim=512))
    p2 = Providers(Config(pgvector_dsn='postgresql://u:p@localhost:5432/db', collection='my_col'))
    with pytest.raises(SafeError, match='incompatible embedding dimensions'):
        await p2.ensure_store(768)


def test_configurable_defaults_and_overrides(monkeypatch):
    monkeypatch.delenv('DECISION_RELEVANCE_MIN', raising=False)
    monkeypatch.delenv('JEV_RELEVANCE_MIN', raising=False)
    cfg = Config()
    assert cfg.chat_model == 'gemma-4-12b-it-qat'
    assert cfg.embedding_model == 'embeddinggemma-2'
    assert cfg.decision_model == 'vllm-d3-mini'
    assert cfg.ocr_model == 'gemma-4-12b-it-qat'
    assert cfg.chat_reasoning is False
    assert cfg.jev_thresholds['relevance_min'] == 0.2

    monkeypatch.setenv('DECISION_RELEVANCE_MIN', '0.65')
    monkeypatch.setenv('OCR_MODEL', 'custom-ocr')
    cfg2 = Config()
    assert cfg2.jev_thresholds['relevance_min'] == 0.65
    assert cfg2.ocr_model == 'custom-ocr'


def test_changed_model_same_dimensions_rejected_at_chat(tmp_path):
    from tests.test_core import FakeProviders
    cfg = Config(storage=tmp_path / 'data', frontend=tmp_path / 'dist', llama_decision_url='', pgvector_dsn='')
    providers = FakeProviders()
    app = create_app(cfg, providers, start_worker=False)
    with TestClient(app) as client:
        register(client, 'tester', 'CorrectHorse1')
        uid = signed_in_user(app.state.db, client)['id']
        row = add_source(app.state.db, cfg, user_id=uid)
        app.state.db.update_source(row['id'], status='ready', stage='complete', active_revision=1)
        app.state.db.run('INSERT OR REPLACE INTO settings VALUES(?,?)',
                         ('embedding_manifest:' + cfg.collection, json.dumps('older-embedding-model')))
        cid = client.post('/api/conversations', json={}).json()['id']
        r = client.post('/api/chat', json={
            'conversation_id': cid, 'message': 'Question', 'kb_ids': [row['kb_id']], 'jev_enabled': False,
        })
        assert 'Embedding model changed' in r.text
