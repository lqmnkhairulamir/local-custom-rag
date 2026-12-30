"""A private, disposable copy of the app for the acceptance scripts that run inside the image.

The copy has its own temporary storage folder, its own administrator and its own Postgres table,
all removed when the script ends. It never opens the running app's SQLite database or its vector
table. The model servers are the real ones.

If a script is killed before it can clean up, the leftovers are a `<name>-*` folder in STORAGE_DIR
and a `<name>_*` table in Postgres.
"""
import os
import secrets
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

import psycopg
from fastapi.testclient import TestClient

from app.config import Config
from app.main import create_app
from app.providers import Providers, _safe_table_name

ADMIN = 'script-admin'


def drop_table(cfg):
    if cfg.pgvector_dsn:
        with psycopg.connect(cfg.pgvector_dsn, autocommit=True) as connection:
            connection.execute(f'DROP TABLE IF EXISTS "{_safe_table_name(cfg.collection)}"')


@contextmanager
def private_config(name, **overrides):
    """A Config with throwaway storage and a throwaway vector table. `name` is a short identifier."""
    storage = Path(os.getenv('STORAGE_DIR', '/app/data')).resolve()
    storage.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=name + '-', dir=storage) as directory:
        cfg = Config(**{'storage': Path(directory), 'collection': f'{name}_{secrets.token_hex(6)}',
                        'admin_username': ADMIN, 'admin_password': 'Aa1-' + secrets.token_urlsafe(16),
                        'password_iterations': 100_000, 'session_cookie_secure': False, **overrides})
        try:
            yield cfg
        finally:
            drop_table(cfg)


@contextmanager
def private_app(name, provider_class=Providers, start_worker=True, **overrides):
    """Yield (client, app, cfg); the client is signed in as the copy's administrator."""
    with private_config(name, **overrides) as cfg:
        app = create_app(cfg, provider_class(cfg), start_worker=start_worker)
        # "localhost" is always an accepted host, whatever ALLOWED_HOSTS is set to.
        with TestClient(app, base_url='http://localhost', raise_server_exceptions=False) as client:
            response = client.post('/api/auth/login', json={'username': cfg.admin_username,
                                                            'password': cfg.admin_password})
            assert response.status_code == 200, response.text
            yield client, app, cfg


def create_library(client, name):
    response = client.post('/api/knowledge-bases', json={'name': name})
    assert response.status_code == 200, response.text
    return response.json()['id']


def upload(client, kb_id, filename, content, mime='text/markdown'):
    """Upload one file and return its source id."""
    response = client.post('/api/sources/upload', data={'kb_id': kb_id},
                           files=[('files', (filename, content, mime))])
    assert response.status_code == 202, response.text
    return response.json()['sources'][0]['id']


def wait_ready(client, source_id, seconds=600):
    deadline = time.monotonic() + seconds
    source = None
    while time.monotonic() < deadline:
        response = client.get('/api/sources/' + source_id)
        assert response.status_code == 200, response.text
        source = response.json()
        if source['status'] == 'ready':
            return source
        if source['status'] == 'error':
            raise AssertionError(('Ingestion failed', source))
        time.sleep(.5)
    raise AssertionError(('Ingestion timed out', source))


def ask(client, question, kb_ids, rerank, conversation_id=None, **extra):
    """Ask one question; return the raw event stream, the conversation and the saved answer."""
    conversation_id = conversation_id or client.post('/api/conversations', json={}).json()['id']
    response = client.post('/api/chat', json={'conversation_id': conversation_id, 'message': question,
                                              'kb_ids': kb_ids, 'jev_enabled': rerank, **extra})
    assert 'event: complete' in response.text and 'event: error' not in response.text, response.text
    conversation = client.get('/api/conversations/' + conversation_id).json()
    return response.text, conversation, conversation['messages'][-1]
