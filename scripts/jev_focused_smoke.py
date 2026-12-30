"""Deterministic acceptance of D3-Mini reranking in the chat endpoint, with a mocked server.

Exercises the real reranking request, response parsing and chat endpoint in a private copy of the
app (see _private_app.py). D3-Mini and the chat model are replaced, so no model server, GPU or
Postgres is needed. The mock rejects any request that is not one relevance question per passage.

    docker compose run --rm -T --no-deps -v "$PWD/scripts:/scripts:ro" chatbot python /scripts/jev_focused_smoke.py
"""
import json
from types import SimpleNamespace
from unittest.mock import patch

import httpx
from langchain_core.documents import Document

from _private_app import create_library, private_app
from app.db import now, uid
from app.providers import Providers

ABSTENTION = 'I do not have sufficient relevant evidence in the selected sources to answer this question.'
QUESTION = 'What time does Atlas open on weekdays?'
NOISE, OTHER, BEST = 'Unrelated noise', 'Other library facts', 'Atlas opens at 9 AM on weekdays.'
SERVER = 'http://d3-mini.test'
# (label, relevance per passage, whether the server fails)
CASES = [('reranked', {NOISE: .1, OTHER: .6, BEST: .99}, False),
         ('filtered_out', {NOISE: .01, OTHER: .05, BEST: .1}, False),
         ('rerank_failure', {NOISE: .1, OTHER: .6, BEST: .99}, True)]


class SyntheticProviders(Providers):
    """The real provider code with synthetic search results and a synthetic chat model."""
    def __init__(self, cfg):
        super().__init__(cfg)
        self.hits = []
        self.chat_calls = []
        self.answer = 'Atlas opens at 9 AM on weekdays [S1].'
        self.chat = SimpleNamespace(astream=self.astream)

    async def retrieve(self, *args):
        return self.hits

    async def astream(self, messages):
        self.chat_calls.append(messages)
        prompt = messages[-1].content[0]['text']
        assert prompt.index('best.md') < prompt.index('other.md'), 'Passages are not in relevance order'
        assert 'noise.md' not in prompt, 'A passage below the floor reached the chat model'
        yield SimpleNamespace(content=self.answer[:20])
        yield SimpleNamespace(content=self.answer[20:])


def main():
    requests, results, verdict = [], [], {}

    def respond(request):
        assert str(request.url) == SERVER + '/v1/systemone', request.url
        body = json.loads(request.content)
        assert set(body['state']) == {'query', 'rubric'} and body['state']['query'].endswith(QUESTION)
        scores = {}
        for key, question in body['questions'].items():
            assert question['type'] == 'noul' and 'deserve a high position' in question['instructions'], question
            passage = next(text for text in verdict['relevance'] if f'"""\n{text}\n"""' in question['instructions'])
            scores[key] = verdict['relevance'][passage]
        requests.append(len(scores))
        if verdict['failure']:
            return httpx.Response(401, text='synthetic failure')
        return httpx.Response(200, json={'answers': {k: {'type': 'noul', 'noul': v} for k, v in scores.items()}})

    def mock_client(**kwargs):
        return httpx.AsyncClient(transport=httpx.MockTransport(respond), **kwargs)

    with private_app('jev_focused', SyntheticProviders, start_worker=False, pgvector_dsn='', auto_title=False,
                     llama_decision_url=SERVER, cosine_floor=.2, jev_thresholds={'relevance_min': .2}) as (client, app, _):
        providers, db = app.state.providers, app.state.db
        kb, source_id = create_library(client, 'Synthetic acceptance'), uid()
        db.run('INSERT INTO sources(id,kb_id,name,kind,status,stage,created_at,active_revision) VALUES(?,?,?,?,?,?,?,?)',
               (source_id, kb, 'facts.md', 'markdown', 'ready', 'complete', now(), 1))
        providers.hits = [
            (Document(page_content=text, metadata={'source_id': source_id, 'revision': 1, 'name': name, 'kind': 'text'}), cosine)
            for name, text, cosine in [('noise.md', NOISE, .95), ('other.md', OTHER, .7), ('best.md', BEST, .21)]]
        assert client.patch('/api/settings', json={'max_evidence': 2, 'top_k': 3}).status_code == 200

        # Only app.providers sees the mock; the test client keeps the real httpx.
        with patch('app.providers.httpx', SimpleNamespace(AsyncClient=mock_client, TransportError=httpx.TransportError)):
            for label, relevance, failure in CASES:
                verdict.update(relevance=relevance, failure=failure)
                providers.chat_calls, before = [], len(requests)
                conversation = client.post('/api/conversations', json={}).json()['id']
                response = client.post('/api/chat', json={'conversation_id': conversation, 'message': QUESTION,
                                                          'kb_ids': [kb], 'jev_enabled': True})
                saved = client.get('/api/conversations/' + conversation).json()['messages'][-1]
                assert requests[before:] == [3], ('Expected one request scoring all three passages', requests[before:])
                if label == 'reranked':
                    assert saved['content'] == providers.answer, saved
                    assert [c['name'] for c in saved['citations']] == ['best.md'], saved
                    assert response.text.count('event: token') == 2, 'Expected streamed tokens, not a buffered answer'
                elif label == 'filtered_out':
                    assert saved['content'] == ABSTENTION and not saved['citations'], saved
                    assert not providers.chat_calls, 'No evidence should skip generation'
                else:
                    assert 'event: error' in response.text and saved['status'] == 'error', saved
                    assert not saved['content'] and not saved['citations'] and not providers.chat_calls, saved
                results.append({'case': label, 'status': saved['status']})
    print(json.dumps({'result': 'PASS', 'd3_mini': 'mocked', 'chat_model': 'synthetic', 'cases': results}, indent=2))


if __name__ == '__main__':
    main()
