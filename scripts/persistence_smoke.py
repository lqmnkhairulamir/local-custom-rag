"""Recreate the app container and verify that saved data survives.

Usage: python3 scripts/persistence_smoke.py [http://127.0.0.1:5757] [--settings]

Run it on the host, only while nobody is using the app: recreating the `chatbot` container
interrupts answers and indexing. It signs in through scripts/_session.py, creates its own library
and conversation, and removes them again. It never removes volumes or existing records, and it does
not touch Postgres, the model servers or the tunnel.

--settings also checks that a saved retrieval setting survives. The previous values are put back
afterwards, but they are then stored in the database, where they override TOP_K, MAX_EVIDENCE and
JEV_ENABLED in .env.
"""
import argparse
import json
import os
import subprocess
import sys
import urllib.request
import uuid
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _session import session  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument('base', nargs='?', default='http://127.0.0.1:5757')
parser.add_argument('--settings', action='store_true', help='also change and restore a retrieval setting')
args = parser.parse_args()
API = args.base.rstrip('/') + '/api'
# The session row lives in the same database, so this cookie must survive the restart too.
SESSION = session()


def send(path, method='GET', body=None, timeout=120):
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(API + path, method=method, data=data,
                                     headers={'Content-Type': 'application/json', 'Cookie': SESSION})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def api(path, method='GET', body=None):
    payload = send(path, method, body)
    return json.loads(payload) if payload else None


def main():
    workspace = Path(__file__).resolve().parent.parent
    settings = api('/settings')
    kb = conversation = None
    changed = False
    try:
        kb = api('/knowledge-bases', 'POST', {'name': 'Persistence acceptance ' + uuid.uuid4().hex[:8]})
        conversation = api('/conversations', 'POST', {'title': 'Persistence acceptance'})
        # An empty library with reranking off gives a saved answer without calling a model.
        answer = send('/chat', 'POST', {'conversation_id': conversation['id'], 'message': 'Adakah bukti tersedia?',
                                        'kb_ids': [kb['id']], 'jev_enabled': False})
        assert b'event: complete' in answer, answer
        messages = api('/conversations/' + conversation['id'])['messages']
        assert len(messages) == 2 and messages[-1]['status'] == 'complete', messages
        new_max = 5 if settings['max_evidence'] != 5 else 6
        if args.settings:
            changed = True
            api('/settings', 'PATCH', {'max_evidence': new_max})
        subprocess.run(['docker', 'compose', 'up', '-d', '--force-recreate', '--no-deps', '--wait',
                        '--wait-timeout', '120', 'chatbot'], cwd=workspace, check=True, timeout=180)
        assert kb['id'] in {row['id'] for row in api('/knowledge-bases')}, 'The library was lost'
        assert api('/conversations/' + conversation['id'])['messages'] == messages, 'The messages were lost'
        if args.settings:
            assert api('/settings')['max_evidence'] == new_max, 'The setting was lost'
        print('PASS session, library and messages' + (' and settings' if args.settings else '')
              + ' survive container recreation; volumes retained.')
    finally:
        if changed:
            api('/settings', 'PATCH', {key: settings[key] for key in ('jev_enabled', 'top_k', 'max_evidence')})
        if conversation:
            api('/conversations/' + conversation['id'], 'DELETE')
        if kb:
            api('/knowledge-bases/' + kb['id'], 'DELETE')


if __name__ == '__main__':
    main()
