"""HTTP acceptance for automatic conversation titles.

Usage: python3 scripts/title_smoke.py [http://127.0.0.1:5757]

Run it on the host while the app is up. It signs in through scripts/_session.py, or uses
RAG_SESSION when that is set. It creates one conversation, sends two questions, and removes it
again. The questions deliberately name no knowledge base, so retrieval and reranking are skipped
and only the chat model is used, to write the title.
The title text itself depends on the local model, so this checks the contract (placeholder
replaced, event arrives before complete, value persisted, rename wins) rather than any wording.
"""
import json
import os
import sys
import urllib.error
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _session import session  # noqa: E402

BASE = (sys.argv[1] if len(sys.argv) > 1 else 'http://127.0.0.1:5757').rstrip('/')
API = BASE + '/api'
PLACEHOLDER = 'New conversation'
SESSION = session()


def request(path, method='GET', body=None, timeout=120):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(API + path, data=data, method=method,
                                 headers={'Content-Type': 'application/json',
                                          'Cookie': SESSION})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as res:
            return res.status, res.read().decode()
    except urllib.error.HTTPError as error:
        return error.code, error.read().decode(errors='replace')


def api(path, method='GET', body=None):
    code, raw = request(path, method, body)
    assert 200 <= code < 300, (path, code, raw)
    return json.loads(raw) if raw else None


def stream(conversation_id, message, kb_ids):
    # jev_enabled is explicit, so this never waits for D3-Mini.
    code, raw = request('/chat', 'POST', {'conversation_id': conversation_id, 'message': message,
                                          'kb_ids': kb_ids, 'jev_enabled': False})
    assert code == 200, (code, raw)
    events = []
    for block in raw.split('\n\n'):
        lines = block.splitlines()
        name = next((line[7:] for line in lines if line.startswith('event: ')), None)
        payload = '\n'.join(line[6:] for line in lines if line.startswith('data: '))
        if name and payload:
            events.append((name, json.loads(payload)))
    return events


def main():
    conversation = api('/conversations', 'POST', {})
    conversation_id = conversation['id']
    assert conversation['title'] == PLACEHOLDER, conversation['title']
    try:
        events = stream(conversation_id, 'What does the library cover?', [])
        names = [name for name, _ in events]
        assert 'error' not in names, events
        assert 'complete' in names, names
        titles = [payload for name, payload in events if name == 'title']
        if titles:
            title = titles[0]['title']
            assert titles[0]['conversation_id'] == conversation_id, titles[0]
            assert title and title != PLACEHOLDER and len(title) <= 60, repr(title)
            assert '\n' not in title, repr(title)
            assert names.index('title') < names.index('complete'), names
            # Persisted before the event was sent: the list and detail agree immediately.
            assert api('/conversations/' + conversation_id)['title'] == title, 'title not stored'
            listed = next(row for row in api('/conversations') if row['id'] == conversation_id)
            assert listed['title'] == title, 'list not updated'
            print('PASS automatic title', json.dumps({'events': names, 'title': title}))
        elif not api('/settings').get('auto_title', True):
            assert api('/conversations/' + conversation_id)['title'] == PLACEHOLDER
            print('PASS automatic titles are disabled (CHAT_AUTO_TITLE=false); placeholder kept')
        else:
            # A build that names conversations must emit the event. Missing here means the server
            # is an older image that only restarted, not one that was rebuilt: name that failure
            # instead of reporting a pass.
            raise AssertionError('this server names conversations but sent no title event: '
                                 'rebuild the image (docker compose up --build -d) so the UI and '
                                 'backend you are testing are the ones that were built')
        api('/conversations/' + conversation_id, 'PATCH', {'title': 'Manual title wins'})
        events = stream(conversation_id, 'A second question.', [])
        assert not [name for name, _ in events if name == 'title'], 'renamed conversation was renamed again'
        assert api('/conversations/' + conversation_id)['title'] == 'Manual title wins'
        print('PASS a manual title is never overwritten and naming runs once')
    finally:
        api('/conversations/' + conversation_id, 'DELETE')


if __name__ == '__main__':
    main()
