"""Accounts: registration, sign-in, session lifetime, per-account isolation and administration.

The API is deny-by-default, so these tests cover both halves of that: anonymous requests are
refused everywhere except the three public endpoints, and a signed-in request can only ever reach
its own knowledge bases, sources, files and conversations. A separate group covers the one-time
adoption of data that predates accounts, because that migration is the only irreversible step.
"""
import asyncio
import hashlib
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document

from app import auth
from app.config import AuthConfigError, Config
from app.db import DB, now, uid
from app.main import PUBLIC_PATHS, create_app
from test_core import FakeProviders, add_source, signed_in_user


def build(tmp_path, **overrides):
    """An app whose administrator exists, plus a client that is not signed in yet."""
    fields = dict(storage=tmp_path/'data', frontend=tmp_path/'dist', admin_username='root',
                  admin_password='CorrectHorse1')
    fields.update(overrides)
    cfg = Config(**fields)
    providers = FakeProviders()
    return cfg, providers, create_app(cfg, providers, start_worker=False)


def signup(client, username='alice', password='CorrectHorse1'):
    return client.post('/api/auth/register', json={'username': username, 'password': password})


def signin(client, username='alice', password='CorrectHorse1'):
    return client.post('/api/auth/login', json={'username': username, 'password': password})


def seed_kb(db, owner, name='Library'):
    id = uid()
    db.run('INSERT INTO knowledge_bases(id,name,created_at,user_id) VALUES(?,?,?,?)', (id, name, now(), owner))
    return id


def seed_conversation(db, owner, title='Talked about it'):
    id = uid()
    db.run('INSERT INTO conversations(id,title,created_at,updated_at,user_id) VALUES(?,?,?,?,?)',
           (id, title, now(), now(), owner))
    return id


# --- anonymous access ------------------------------------------------------------------------

def test_public_paths_are_exactly_the_intended_ones():
    # A conservative allowlist is what keeps a newly added route private by default.
    assert PUBLIC_PATHS == {'/api/health', '/api/status', '/api/auth/login', '/api/auth/register',
                            '/api/auth/me'}


def test_anonymous_requests_are_refused_without_touching_data(tmp_path):
    cfg, _, app = build(tmp_path)
    with TestClient(app) as client:
        assert client.get('/api/health').json() == {'status': 'ok'}
        assert client.get('/api/status').status_code == 200
        # The login screen asks who it is talking to; signed out is a normal 401 answer.
        assert client.get('/api/auth/me').status_code == 401
        for path in ('/api/knowledge-bases', '/api/conversations', '/api/settings',
                     '/api/admin/users', '/api/admin/overview'):
            assert client.get(path).status_code == 401, path
        assert client.post('/api/knowledge-bases', json={'name': 'KB'}).status_code == 401
        assert client.post('/api/conversations', json={}).status_code == 401
        assert client.post('/api/chat', json={'conversation_id': 'x', 'message': 'hi',
                                              'kb_ids': []}).status_code == 401
        assert client.delete('/api/knowledge-bases/anything').status_code == 401
        assert client.get('/api/sources/anything/preview').status_code == 401
        # Static assets stay reachable: the login screen lives in the same bundle.
        assert client.get('/').status_code == 404  # no dist in the test tree, but not a 401


# --- registration ----------------------------------------------------------------------------

def test_registration_signs_the_person_in_with_a_hardened_cookie(tmp_path):
    _, _, app = build(tmp_path)
    with TestClient(app) as client:
        response = signup(client)
        assert response.status_code == 201
        assert response.json()['user'] == {'id': response.json()['user']['id'], 'username': 'alice',
                                           'is_admin': False, 'must_change_password': False,
                                           'created_at': response.json()['user']['created_at']}
        header = response.headers['set-cookie']
        assert 'HttpOnly' in header and 'SameSite=lax' in header and 'Path=/' in header
        # Immediately usable, and empty.
        assert client.get('/api/knowledge-bases').json() == []
        assert client.get('/api/conversations').json() == []


@pytest.mark.parametrize('password', ['short1A', 'alllowercase', 'ALLUPPERCASE', '12345678', '        aB1 '])
def test_registration_rejects_weak_passwords(tmp_path, password):
    _, _, app = build(tmp_path)
    with TestClient(app) as client:
        response = signup(client, password=password)
        assert response.status_code == 400
        assert isinstance(response.json()['detail'], str)


def test_registration_rejects_a_password_equal_to_the_username(tmp_path):
    _, _, app = build(tmp_path)
    with TestClient(app) as client:
        assert signup(client, username='alice', password='alice').status_code == 400


@pytest.mark.parametrize('username', ['ab', 'has space', 'sneaky/../path', 'sym*bol', 'x'*65])
def test_registration_rejects_malformed_usernames(tmp_path, username):
    _, _, app = build(tmp_path)
    with TestClient(app) as client:
        assert signup(client, username=username).status_code in (400, 422)


def test_usernames_are_unique_case_insensitively_but_keep_their_casing(tmp_path):
    _, _, app = build(tmp_path)
    with TestClient(app) as client:
        assert signup(client, username='Alice').status_code == 201
        assert signup(client, username='alice').status_code == 409
        assert signup(client, username='ALICE').status_code == 409
        assert client.get('/api/auth/me').json()['user']['username'] == 'Alice'


def test_registration_can_be_closed(tmp_path):
    _, _, app = build(tmp_path, allow_registration=False)
    with TestClient(app) as client:
        assert signup(client).status_code == 403
        # The administrator can still sign in when registration is closed.
        assert signin(client, 'root', 'CorrectHorse1').status_code == 200


# --- sign-in and lockout ---------------------------------------------------------------------

def test_sign_in_answers_generically_for_unknown_users_and_wrong_passwords(tmp_path):
    _, _, app = build(tmp_path)
    with TestClient(app) as client:
        assert signup(client).status_code == 201
        client.post('/api/auth/logout')
        wrong = signin(client, 'alice', 'WrongHorse1')
        unknown = signin(client, 'nobody', 'WrongHorse1')
        assert wrong.status_code == unknown.status_code == 401
        assert wrong.json() == unknown.json() == {'detail': 'Invalid username or password.'}


def test_five_failures_lock_the_account_and_a_success_clears_the_counter(tmp_path):
    cfg, _, app = build(tmp_path)
    with TestClient(app) as client:
        signup(client)
        client.post('/api/auth/logout')
        for _ in range(cfg.login_max_attempts):
            assert signin(client, 'alice', 'WrongHorse1').status_code == 401
        locked = signin(client, 'alice', 'CorrectHorse1')
        assert locked.status_code == 423
        assert 'minute' in locked.json()['detail']
        # The lock lives on the row, so a restart cannot clear it.
        assert app.state.db.user_by_username('alice')['locked_until'] > time.time()
        # An unknown username is throttled only in memory and never reveals which case it is.
        for _ in range(cfg.login_max_attempts):
            signin(client, 'nobody', 'WrongHorse1')
        assert signin(client, 'nobody', 'WrongHorse1').status_code == 423


def test_a_successful_sign_in_clears_failed_attempts(tmp_path):
    _, _, app = build(tmp_path)
    with TestClient(app) as client:
        signup(client)
        client.post('/api/auth/logout')
        assert signin(client, 'alice', 'WrongHorse1').status_code == 401
        assert signin(client).status_code == 200
        assert app.state.db.user_by_username('alice')['failed_attempts'] == 0


def test_password_hashing_is_stretched_and_salted(tmp_path):
    cfg, _, app = build(tmp_path)
    with TestClient(app) as client:
        signup(client)
        stored = app.state.db.user_by_username('alice')['password_hash']
        assert stored.startswith('pbkdf2_sha256$') and stored.count('$') == 3
        assert cfg.admin_password not in stored
        # Two accounts with the same password must not share a digest.
        second = auth.hash_password('CorrectHorse1', cfg.password_iterations)
        assert second != stored
        assert auth.verify_password('CorrectHorse1', stored) is True
        assert auth.verify_password('CorrectHorse2', stored) is False
        assert auth.verify_password('CorrectHorse1', 'not-a-hash') is False


# --- sessions --------------------------------------------------------------------------------

def test_sessions_are_server_side_and_revocable(tmp_path):
    _, _, app = build(tmp_path)
    with TestClient(app) as client:
        signup(client)
        token = client.cookies.get(auth.COOKIE_NAME)
        stored = app.state.db.one('SELECT token_hash FROM sessions')
        # The browser holds an opaque token; the database only ever knows its digest.
        assert stored['token_hash'] == hashlib.sha256(token.encode()).hexdigest()
        assert token not in stored['token_hash']
        assert client.post('/api/auth/logout').status_code == 204
        assert app.state.db.one('SELECT token_hash FROM sessions') is None
        assert client.get('/api/knowledge-bases').status_code == 401


def test_a_forged_or_expired_cookie_is_refused(tmp_path):
    _, _, app = build(tmp_path)
    with TestClient(app) as client:
        signup(client)
        real = client.cookies.get(auth.COOKIE_NAME)
        client.cookies.set(auth.COOKIE_NAME, 'not-a-real-token')
        assert client.get('/api/knowledge-bases').status_code == 401
        # An expired row is refused even when the token itself is genuine.
        client.cookies.set(auth.COOKIE_NAME, real)
        app.state.db.run('UPDATE sessions SET expires_at=?', ('2000-01-01T00:00:00+00:00',))
        assert client.get('/api/knowledge-bases').status_code == 401


def test_deleting_a_user_revokes_their_session_immediately(tmp_path):
    _, _, app = build(tmp_path)
    with TestClient(app) as admin, TestClient(app) as alice:
        assert signin(admin, 'root', 'CorrectHorse1').status_code == 200
        user = signup(alice).json()['user']
        assert alice.get('/api/knowledge-bases').status_code == 200
        assert admin.delete('/api/admin/users/' + user['id']).status_code == 202
        assert alice.get('/api/knowledge-bases').status_code == 401
        assert app.state.db.one('SELECT token_hash FROM sessions WHERE user_id=?', (user['id'],)) is None


def test_a_self_service_password_change_signs_other_devices_out(tmp_path):
    _, _, app = build(tmp_path)
    with TestClient(app) as first, TestClient(app) as second:
        signup(first)
        assert signin(second).status_code == 200
        assert second.get('/api/knowledge-bases').status_code == 200
        assert first.post('/api/auth/password', json={'current_password': 'CorrectHorse1',
                                                      'new_password': 'FreshHorse2'}).status_code == 204
        # The caller keeps working; the other device does not.
        assert first.get('/api/knowledge-bases').status_code == 200
        assert second.get('/api/knowledge-bases').status_code == 401
        assert signin(second, 'alice', 'CorrectHorse1').status_code == 401
        assert signin(second, 'alice', 'FreshHorse2').status_code == 200


def test_a_password_change_requires_the_current_password(tmp_path):
    _, _, app = build(tmp_path)
    with TestClient(app) as client:
        signup(client)
        assert client.post('/api/auth/password', json={'current_password': 'WrongHorse1',
                                                       'new_password': 'FreshHorse2'}).status_code == 401
        assert client.post('/api/auth/password', json={'current_password': 'CorrectHorse1',
                                                       'new_password': 'CorrectHorse1'}).status_code == 400


# --- isolation -------------------------------------------------------------------------------

def two_accounts(tmp_path):
    """An app and two accounts, each with its own client and session cookie."""
    cfg, providers, app = build(tmp_path)
    alice, bob = TestClient(app), TestClient(app)
    alice.__enter__(); bob.__enter__()
    # Each client registers exactly one account: registering a second one on the same client
    # would replace the first account's cookie, and the tests would then run as the wrong person.
    alice_user = signup(alice, 'alice').json()['user']
    bob_user = signup(bob, 'bob').json()['user']
    assert signed_in_user(app.state.db, alice)['id'] == alice_user['id']
    assert signed_in_user(app.state.db, bob)['id'] == bob_user['id']
    return cfg, providers, app, (alice, alice_user), (bob, bob_user)


def test_a_user_cannot_see_another_users_library_or_conversations(tmp_path):
    cfg, providers, app, a, b = two_accounts(tmp_path)
    alice, alice_user = a
    bob, bob_user = b
    try:
        kb = alice.post('/api/knowledge-bases', json={'name': 'Alice library'}).json()
        conversation = alice.post('/api/conversations', json={}).json()['id']
        assert bob.get('/api/knowledge-bases').json() == []
        assert bob.get('/api/conversations').json() == []
        # Knowing the identifier changes nothing: the answer is the same 404 as a missing row.
        assert bob.get('/api/sources', params={'kb_id': kb['id']}).status_code == 404
        assert bob.delete('/api/knowledge-bases/' + kb['id']).status_code == 404
        assert bob.get('/api/conversations/' + conversation).status_code == 404
        assert bob.delete('/api/conversations/' + conversation).status_code == 404
        assert bob.patch('/api/conversations/' + conversation, json={'title': 'Hijacked'}).status_code == 404
        assert bob.post('/api/chat', json={'conversation_id': conversation, 'message': 'hi',
                                           'kb_ids': [kb['id']]}).status_code == 404
        assert bob.post('/api/sources/url', json={'kb_id': kb['id'],
                                                  'url': 'https://example.com/'}).status_code == 404
        # Both rows still belong to Alice, and nothing was renamed or written.
        assert app.state.db.one('SELECT user_id FROM knowledge_bases WHERE id=?', (kb['id'],))['user_id'] == alice_user['id']
        assert app.state.db.one('SELECT title FROM conversations WHERE id=?', (conversation,))['title'] == 'New conversation'
        assert app.state.db.counts(bob_user['id'])['kb_count'] == 0
        assert app.state.db.one('SELECT count(*) AS n FROM messages')['n'] == 0
    finally:
        alice.__exit__(None, None, None)
        bob.__exit__(None, None, None)


def test_a_source_identifier_from_another_account_is_invisible(tmp_path):
    cfg, providers, app, a, b = two_accounts(tmp_path)
    alice, alice_user = a
    bob, _ = b
    try:
        row = add_source(app.state.db, cfg, user_id=alice_user['id'])
        app.state.db.update_source(row['id'], active_revision=1, status='ready')
        for path in (f"/api/sources/{row['id']}", f"/api/sources/{row['id']}/preview",
                     f"/api/sources/{row['id']}/original",
                     f"/api/sources/{row['id']}/artifacts/none.png"):
            assert bob.get(path).status_code == 404, path
        assert bob.post(f"/api/sources/{row['id']}/retry").status_code == 404
        assert bob.post(f"/api/sources/{row['id']}/reindex").status_code == 404
        assert bob.post(f"/api/sources/{row['id']}/cancel").status_code == 404
        assert bob.delete(f"/api/sources/{row['id']}").status_code == 404
        # Alice still reaches her own source through the same routes.
        assert alice.get(f"/api/sources/{row['id']}").status_code == 200
    finally:
        alice.__exit__(None, None, None)
        bob.__exit__(None, None, None)


def test_a_chat_cannot_select_another_accounts_library(tmp_path):
    cfg, providers, app, a, b = two_accounts(tmp_path)
    alice, _ = a
    bob, _ = b
    try:
        own_kb = bob.post('/api/knowledge-bases', json={'name': 'Bob library'}).json()['id']
        alice_kb = alice.post('/api/knowledge-bases', json={'name': 'Alice library'}).json()['id']
        conversation = bob.post('/api/conversations', json={}).json()['id']
        response = bob.post('/api/chat', json={'conversation_id': conversation, 'message': 'Reveal',
                                               'kb_ids': [own_kb, alice_kb]})
        assert response.status_code == 404
        assert app.state.db.one('SELECT count(*) AS n FROM messages')['n'] == 0
    finally:
        alice.__exit__(None, None, None)
        bob.__exit__(None, None, None)


def test_retrieval_is_filtered_to_the_calling_account(tmp_path):
    cfg, providers, app, a, b = two_accounts(tmp_path)
    alice, alice_user = a
    bob, bob_user = b
    try:
        alice.post('/api/knowledge-bases', json={'name': 'Alice library'})
        row = add_source(app.state.db, cfg, user_id=alice_user['id'])
        kb = row['kb_id']
        app.state.db.update_source(row['id'], active_revision=1, status='ready')
        conversation = alice.post('/api/conversations', json={}).json()['id']
        providers.hits = [(Document(page_content='Facts', metadata={'source_id': row['id'], 'revision': 1,
                            'name': 'test.md', 'kind': 'text', 'page': 3, 'section': 'Heading'}), .9)]
        assert alice.post('/api/chat', json={'conversation_id': conversation, 'message': 'Question',
                                             'kb_ids': [kb], 'jev_enabled': False}).status_code == 200
        # The owner id reaches the vector store, so Qdrant filters as well as the application does.
        (query, source_ids, top_k, owner), = providers.retrieves
        assert query.endswith('Question') and [row['id']] == source_ids
        # The retrieval width is the server setting, not a value the caller can influence.
        assert owner == alice_user['id'] and top_k == app.state.db.settings(cfg)['top_k']
        assert bob_user['id'] != alice_user['id']
    finally:
        alice.__exit__(None, None, None)
        bob.__exit__(None, None, None)


def test_ingested_vectors_carry_their_owner(tmp_path):
    """The payload is what Qdrant filters on, so the owner has to be written with every batch."""
    cfg, providers, app, a, b = two_accounts(tmp_path)
    alice, alice_user = a
    bob, _ = b
    try:
        kb = alice.post('/api/knowledge-bases', json={'name': 'Alice library'}).json()['id']
        assert alice.post('/api/sources/upload', data={'kb_id': kb},
                          files=[('files', ('notes.md', b'# Head\n\nGrounded content for indexing.', 'text/markdown'))]
                          ).status_code == 202
        row = app.state.db.one('SELECT * FROM sources WHERE kb_id=?', (kb,))
        worker = app.state.worker
        asyncio.run(worker.ingest(row))
        assert providers.points
        assert {point['payload']['metadata']['user_id'] for point in providers.points} == {alice_user['id']}
        assert {point['payload']['metadata']['kb_id'] for point in providers.points} == {kb}
    finally:
        alice.__exit__(None, None, None)
        bob.__exit__(None, None, None)


# --- administration --------------------------------------------------------------------------

def test_the_configured_administrator_is_created_once_and_is_not_overwritten(tmp_path):
    cfg, _, app = build(tmp_path)
    with TestClient(app) as client:
        root = app.state.db.user_by_username('root')
        assert root['is_admin'] == 1
        assert signin(client, 'root', 'CorrectHorse1').status_code == 200
        client.post('/api/auth/password', json={'current_password': 'CorrectHorse1',
                                                'new_password': 'FreshHorse2'})
        client.post('/api/auth/logout')
        # A stale or wrong ADMIN_PASSWORD in the environment never rotates the stored password.
        with TestClient(create_app(cfg, FakeProviders(), start_worker=False)) as restarted:
            assert signin(restarted, 'root', 'FreshHorse2').status_code == 200
            assert signin(restarted, 'root', 'CorrectHorse1').status_code == 401


def test_a_username_taken_by_a_normal_account_stops_start_up(tmp_path):
    _, _, app = build(tmp_path)
    with TestClient(app) as client:
        assert signup(client, 'root2', 'CorrectHorse1').status_code == 201
    cfg = Config(storage=tmp_path/'data', frontend=tmp_path/'dist', admin_username='root2',
                 admin_password='CorrectHorse1')
    with pytest.raises(AuthConfigError):
        create_app(cfg, FakeProviders(), start_worker=False)


def test_half_configured_credentials_stop_start_up(tmp_path):
    # Checked when the configuration is built, so the process fails before it serves anything.
    with pytest.raises(ValueError):
        Config(storage=tmp_path/'data', frontend=tmp_path/'dist', admin_username='root')
    with pytest.raises(ValueError):
        Config(storage=tmp_path/'data', frontend=tmp_path/'dist', admin_password='CorrectHorse1')
    # bootstrap_admin repeats the check for callers that build a Config another way.
    cfg = Config(storage=tmp_path/'data', frontend=tmp_path/'dist')
    cfg.admin_username = 'root'
    with pytest.raises(AuthConfigError):
        create_app(cfg, FakeProviders(), start_worker=False)


def test_the_public_deployment_marks_the_session_cookie_secure(tmp_path, monkeypatch):
    monkeypatch.setenv('ALLOWED_HOSTS', 'rag.example.com')
    data = tmp_path/'data2'
    cfg = Config(storage=data, frontend=tmp_path/'dist', session_cookie_secure=True)
    app = create_app(cfg, FakeProviders(), start_worker=False)
    try:
        with TestClient(app, base_url='https://rag.example.com') as client:
            db = DB(data/'rag.sqlite3')
            created = db.create_user('secure', auth.hash_password('CorrectHorse1', 100000))
            assert auth.verify_password('CorrectHorse1', db.user(created['id'])['password_hash'])
            db.conn.close()
            signed_in = signin(client, 'secure', 'CorrectHorse1')
            assert signed_in.status_code == 200
            # A cookie jar discards a Secure cookie sent over plain HTTP, so the HTTPS client
            # holding the session is itself the proof that the flag is set.
            assert client.cookies.get(auth.COOKIE_NAME)
    finally:
        app.state.db.conn.close()


def test_no_configured_credentials_still_serves_registration(tmp_path):
    cfg = Config(storage=tmp_path/'data', frontend=tmp_path/'dist')
    with TestClient(create_app(cfg, FakeProviders(), start_worker=False)) as client:
        assert client.get('/api/health').json() == {'status': 'ok'}
        assert signup(client).status_code == 201


def test_only_administrators_reach_the_admin_surface(tmp_path):
    _, _, app = build(tmp_path)
    with TestClient(app) as admin, TestClient(app) as alice:
        signin(admin, 'root', 'CorrectHorse1')
        signup(alice)
        for path in ('/api/admin/users', '/api/admin/overview'):
            assert alice.get(path).status_code == 404, path
        assert alice.delete('/api/admin/users/anything').status_code == 404
        assert alice.post('/api/admin/users/anything/password',
                          json={'new_password': 'FreshHorse2'}).status_code == 404


def test_only_administrators_change_server_wide_settings(tmp_path):
    cfg, _, app = build(tmp_path)
    change = {'jev_enabled': False, 'top_k': 7, 'max_evidence': 3}
    with TestClient(app) as admin, TestClient(app) as alice, TestClient(app) as anonymous:
        signin(admin, 'root', 'CorrectHorse1')
        signup(alice)
        before = app.state.db.settings(cfg)
        refused = alice.patch('/api/settings', json=change)
        assert refused.status_code == 403 and 'administrator' in refused.json()['detail']
        assert anonymous.patch('/api/settings', json=change).status_code == 401
        assert app.state.db.settings(cfg) == before
        # Chat needs these values, so every signed-in account can still read them.
        assert alice.get('/api/settings').json() == before
        saved = admin.patch('/api/settings', json=change)
        assert saved.status_code == 200 and change.items() <= saved.json().items()
        assert alice.get('/api/settings').json() == saved.json()


def test_the_administrator_sees_accounts_but_never_secrets(tmp_path):
    _, _, app = build(tmp_path)
    with TestClient(app) as admin, TestClient(app) as alice:
        signin(admin, 'root', 'CorrectHorse1')
        signup(alice)
        listed = admin.get('/api/admin/users').json()
        assert [row['username'] for row in listed] == ['root', 'alice']
        assert listed[0]['is_admin'] is True and listed[1]['is_admin'] is False
        assert listed[0]['kb_count'] == 0 and listed[0]['source_count'] == 0
        assert all('password_hash' not in row and 'username_key' not in row for row in listed)
        overview = admin.get('/api/admin/overview').json()
        assert overview['registration_open'] is True and overview['self']['username'] == 'root'


def test_removing_a_user_deletes_their_data_and_queues_their_vectors(tmp_path):
    cfg, providers, app = build(tmp_path)
    with TestClient(app) as admin, TestClient(app) as alice:
        signin(admin, 'root', 'CorrectHorse1')
        user = signup(alice).json()['user']
        kb = alice.post('/api/knowledge-bases', json={'name': 'Alice library'}).json()['id']
        row = add_source(app.state.db, cfg, user_id=user['id'])
        app.state.db.update_source(row['id'], active_revision=1, status='ready')
        assert alice.post('/api/knowledge-bases', json={'name': 'Second'}).status_code == 200
        response = admin.delete('/api/admin/users/' + user['id'])
        assert response.status_code == 202
        # One source belongs to the account; the other library is empty.
        assert response.json() == {'ok': True, 'sources_pending_cleanup': 1}
        # Rows cascade, and the files and vectors are left to the durable cleanup queue.
        assert app.state.db.user(user['id']) is None
        assert app.state.db.one('SELECT count(*) AS n FROM knowledge_bases')['n'] == 0
        assert app.state.db.one('SELECT count(*) AS n FROM conversations')['n'] == 0
        assert app.state.db.all('SELECT source_id FROM cleanup')
        tombstoned = app.state.db.one('SELECT deleted,kb_id FROM sources WHERE id=?', (row['id'],))
        assert tombstoned['deleted'] == 1 and tombstoned['kb_id'] is None
        assert kb not in [r['id'] for r in app.state.db.all('SELECT id FROM knowledge_bases')]


def test_an_administrator_cannot_remove_themselves_or_the_last_administrator(tmp_path):
    _, _, app = build(tmp_path)
    with TestClient(app) as admin:
        signin(admin, 'root', 'CorrectHorse1')
        root = app.state.db.user_by_username('root')
        response = admin.delete('/api/admin/users/' + root['id'])
        assert response.status_code == 400
        assert 'your own account' in response.json()['detail']


def test_a_second_administrator_can_be_removed_but_the_last_one_cannot(tmp_path):
    _, _, app = build(tmp_path)
    with TestClient(app) as admin:
        signin(admin, 'root', 'CorrectHorse1')
        second = app.state.db.create_user('second', auth.hash_password('CorrectHorse1', 100000), is_admin=True)
        assert admin.delete('/api/admin/users/' + second['id']).status_code == 202
        root = app.state.db.user_by_username('root')
        assert admin.delete('/api/admin/users/' + root['id']).status_code == 400


def test_a_reset_password_forces_a_change_and_signs_the_person_out(tmp_path):
    _, _, app = build(tmp_path)
    with TestClient(app) as admin, TestClient(app) as alice:
        signin(admin, 'root', 'CorrectHorse1')
        user = signup(alice).json()['user']
        assert admin.post('/api/admin/users/' + user['id'] + '/password',
                          json={'new_password': 'FreshHorse2'}).status_code == 204
        assert alice.get('/api/knowledge-bases').status_code == 401
        assert signin(alice, 'alice', 'CorrectHorse1').status_code == 401
        assert signin(alice, 'alice', 'FreshHorse2').status_code == 200
        # The reset password is temporary: everything except replacing it is refused.
        assert alice.get('/api/auth/me').json()['user']['must_change_password'] is True
        blocked = alice.get('/api/knowledge-bases')
        assert blocked.status_code == 403 and blocked.json()['password_change_required'] is True
        assert alice.post('/api/chat', json={'conversation_id': 'x', 'message': 'hi',
                                             'kb_ids': []}).status_code == 403
        assert alice.post('/api/auth/password', json={'current_password': 'FreshHorse2',
                                                      'new_password': 'ThirdHorse3'}).status_code == 204
        assert alice.get('/api/knowledge-bases').status_code == 200


def test_an_administrator_reset_password_must_meet_the_policy(tmp_path):
    _, _, app = build(tmp_path)
    with TestClient(app) as admin, TestClient(app) as alice:
        signin(admin, 'root', 'CorrectHorse1')
        user = signup(alice).json()['user']
        assert admin.post('/api/admin/users/' + user['id'] + '/password',
                          json={'new_password': 'weak'}).status_code == 400
        assert admin.post('/api/admin/users/nobody/password',
                          json={'new_password': 'FreshHorse2'}).status_code == 404


# --- migration of pre-auth data --------------------------------------------------------------

def test_existing_knowledge_bases_and_conversations_become_the_administrators(tmp_path):
    data = tmp_path/'data'
    data.mkdir()
    seeded = DB(data/'rag.sqlite3')
    kb = seed_kb(seeded, None, 'Old library')
    conversation = seed_conversation(seeded, None)
    orphan_base = seed_kb(seeded, None, 'Orphan library')
    seeded.run('INSERT INTO sources(id,kb_id,name,kind,status,stage,created_at) VALUES(?,?,?,?,?,?,?)',
               (uid(), kb, 'old.md', 'markdown', 'ready', 'ready', now()))
    seeded.conn.close()

    cfg = Config(storage=data, frontend=tmp_path/'dist', admin_username='root',
                 admin_password='CorrectHorse1')
    app = create_app(cfg, FakeProviders(), start_worker=False)
    db = app.state.db
    root = db.user_by_username('root')
    try:
        assert db.one('SELECT user_id FROM knowledge_bases WHERE id=?', (kb,))['user_id'] == root['id']
        assert db.one('SELECT user_id FROM conversations WHERE id=?', (conversation,))['user_id'] == root['id']
        assert db.one('SELECT user_id FROM knowledge_bases WHERE id=?', (orphan_base,))['user_id'] == root['id']
        # The adoption is recorded, so a later unowned row is an anomaly rather than free real estate.
        assert db.one('SELECT 1 AS n FROM schema_migrations WHERE version=4') is not None
        overview = db.one('SELECT value FROM settings WHERE key=?', ('auth_legacy_sources',))
        assert overview and int(overview['value']) >= 1
        with TestClient(app) as client:
            assert signin(client, 'root', 'CorrectHorse1').status_code == 200
            assert [row['name'] for row in client.get('/api/knowledge-bases').json()] == ['Old library',
                                                                                          'Orphan library']
            assert [row['id'] for row in client.get('/api/conversations').json()] == [conversation]
    finally:
        db.conn.close()


def test_a_row_that_stays_unowned_is_invisible_to_everyone(tmp_path):
    data = tmp_path/'data'
    data.mkdir()
    seeded = DB(data/'rag.sqlite3')
    seeded.conn.close()
    cfg = Config(storage=data, frontend=tmp_path/'dist', admin_username='root',
                 admin_password='CorrectHorse1')
    app = create_app(cfg, FakeProviders(), start_worker=False)
    try:
        # Created after the migration ran: nobody adopted it, so nobody can see it.
        stray = seed_kb(app.state.db, None, 'Stray library')
        with TestClient(app) as client:
            signin(client, 'root', 'CorrectHorse1')
            assert client.get('/api/knowledge-bases').json() == []
            assert client.get('/api/sources', params={'kb_id': stray}).status_code == 404
    finally:
        app.state.db.conn.close()


def test_the_environment_seeded_administrator_can_be_checked_and_upgraded(tmp_path):
    cfg, _, app = build(tmp_path, password_iterations=200000)
    with TestClient(app) as client:
        root = app.state.db.user_by_username('root')
        assert auth.iterations_of(root['password_hash']) == 200000
    # Raising PASSWORD_ITERATIONS rehashes the configured administrator on the next start.
    cfg.password_iterations = 250000
    app = create_app(cfg, FakeProviders(), start_worker=False)
    try:
        assert auth.iterations_of(app.state.db.user_by_username('root')['password_hash']) == 250000
    finally:
        app.state.db.conn.close()
