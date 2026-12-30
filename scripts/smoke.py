"""HTTP acceptance checks against a running app.

Usage: python3 scripts/smoke.py [http://127.0.0.1:5757]

Run it on the host while the app is up. It signs in through scripts/_session.py, or uses
RAG_SESSION when that already carries `atlas_session=...`. Only removes the test records created by
this script. It asks no questions, so it does not wake the models.
"""
import json
import os
import sys
import urllib.request
import urllib.error

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _session import session  # noqa: E402

BASE = (sys.argv[1] if len(sys.argv) > 1 else 'http://127.0.0.1:5757').rstrip('/')
SESSION = session()


def request(path, method='GET', body=None, headers=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(BASE + path, data=data, method=method,
        headers={'Content-Type': 'application/json', 'Cookie': SESSION, **(headers or {})})
    try:
        with urllib.request.urlopen(req, timeout=30) as res:
            raw = res.read()
            return res.status, res.headers, raw
    except urllib.error.HTTPError as e:
        return e.code, e.headers, e.read()


def api(path, method='GET', body=None):
    code, _, raw = request('/api' + path, method, body)
    assert 200 <= code < 300, (path, code, raw.decode(errors='replace'))
    return json.loads(raw) if raw else None


def main():
    assert api('/health')['status'] == 'ok'
    code, headers, raw = request('/')
    assert code == 200 and 'text/html' in headers.get('Content-Type', '')
    assert b'<div id="root"' in raw or b"<div id='root'" in raw
    print('PASS frontend and API share port 5757')
    code, _, raw = request('/openapi.json')
    assert code == 200 and '/api/chat' in json.loads(raw)['paths']
    print('PASS OpenAPI exposes chat')
    providers = api('/status')
    names = ('llamacpp', 'pgvector', 'd3_mini', 'ocr')
    for name in names:
        assert isinstance(providers[name]['ready'], bool)
        assert isinstance(providers[name]['detail'], str)
    print('PASS provider status', {name: providers[name] for name in names})
    assert 'API_KEY' not in json.dumps(providers.get('settings', {}))
    kb = conversation = None
    try:
        kb = api('/knowledge-bases', 'POST', {'name': 'Smoke test · Bahasa Melayu'})
        assert kb['id'] in {x['id'] for x in api('/knowledge-bases')}
        sources = api('/sources?kb_id=' + kb['id'])
        assert sources['total'] == 0
        conversation = api('/conversations', 'POST', {'title': 'Smoke acceptance'})
        assert api('/conversations/' + conversation['id'])['messages'] == []
        print('PASS persistent KB and conversation CRUD')
        # Missing source previews must not fall through to the frontend shell.
        code, _, _ = request('/api/sources/not-a-source/preview')
        assert code == 404
        code, _, _ = request('/api/does-not-exist')
        assert code == 404
        print('PASS API 404 routes')
        # Local deployment still must reject a hostile browser origin.
        code, _, _ = request('/api/knowledge-bases', 'POST', {'name': 'must-not-exist'},
            {'Origin': 'https://attacker.invalid'})
        assert code in (400, 403), ('Hostile origin unexpectedly permitted', code)
        print('PASS cross-origin mutation protection')
    finally:
        if conversation:
            api('/conversations/' + conversation['id'], 'DELETE')
        if kb:
            api('/knowledge-bases/' + kb['id'], 'DELETE')
    print('All HTTP acceptance checks passed.')


if __name__ == '__main__':
    main()
