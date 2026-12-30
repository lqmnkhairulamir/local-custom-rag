"""HTTP acceptance for accounts: the sign-in gate, per-account isolation and administrator removal.

Run it inside the app container, because it needs the app's SQLite file:

    docker compose exec -T chatbot python - < scripts/accounts_smoke.py

Registers a throwaway account, proves it cannot reach the administrator's data, then removes it
with an administrator session. It creates and deletes only its own throwaway rows, never touches
existing knowledge bases or conversations, and calls no model.

The administrator session is obtained without knowing the password: this script creates a session
row for the first administrator directly in the SQLite file and signs it out again afterwards, so
no credential is passed on a command line or stored in the script.
"""
import argparse
import json
import sqlite3
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

USERNAME = 'smoke-account'
PASSWORD = 'SmokeHorse1'


def request(base, path, method='GET', body=None, cookie=None, timeout=60):
    data = json.dumps(body).encode() if body is not None else None
    headers = {'Content-Type': 'application/json'}
    if cookie:
        headers['Cookie'] = cookie
    req = urllib.request.Request(base + '/api' + path, data=data, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as res:
            return res.status, res.read().decode(), res.headers.get('Set-Cookie') or ''
    except urllib.error.HTTPError as error:
        return error.code, error.read().decode(errors='replace'), error.headers.get('Set-Cookie') or ''


def cookie_of(header):
    return header.split(';', 1)[0] if header else None


def admin_session(storage, ttl_seconds=600):
    """A real session row for the first administrator, so the administrator API can be exercised."""
    import hashlib
    import secrets
    connection = sqlite3.connect(Path(storage) / 'rag.sqlite3')
    connection.row_factory = sqlite3.Row
    try:
        admin = connection.execute('SELECT * FROM users WHERE is_admin=1 ORDER BY created_at LIMIT 1').fetchone()
        if not admin:
            raise SystemExit('No administrator exists in this database; start the app once with '
                             'ADMIN_USERNAME and ADMIN_PASSWORD set.')
        token = secrets.token_urlsafe(32)
        digest = hashlib.sha256(token.encode()).hexdigest()
        stamp = time.strftime('%Y-%m-%dT%H:%M:%S+00:00', time.gmtime())
        expiry = time.strftime('%Y-%m-%dT%H:%M:%S+00:00', time.gmtime(time.time() + ttl_seconds))
        connection.execute('INSERT INTO sessions VALUES(?,?,?,?,?)', (digest, admin['id'], stamp, expiry, stamp))
        connection.commit()
        return token, digest, admin['id']
    finally:
        connection.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('base', nargs='?', default='http://127.0.0.1:5757')
    parser.add_argument('--storage', default='/app/data', help='directory holding rag.sqlite3')
    args = parser.parse_args()
    base = args.base.rstrip('/')
    checks = []

    def check(name, condition, detail=''):
        checks.append((name, bool(condition), detail))
        print(f'{"PASS" if condition else "FAIL"}  {name}{"  " + str(detail) if detail and not condition else ""}')

    admin_token, admin_digest, admin_id = admin_session(args.storage)
    cookie = f'atlas_session={admin_token}'
    try:
        # 1. The gate.
        status, _, _ = request(base, '/knowledge-bases')
        check('anonymous data request is refused', status == 401, status)
        status, _, _ = request(base, '/health')
        check('liveness stays public', status == 200, status)
        status, _, _ = request(base, '/status')
        check('readiness stays public', status == 200, status)

        # 2. Registration and the empty workspace it starts with.
        status, raw, header = request(base, '/auth/register', 'POST',
                                      {'username': USERNAME, 'password': PASSWORD}, cookie)
        if status == 409:  # a previous run left the account behind
            status, raw, header = request(base, '/auth/login', 'POST',
                                          {'username': USERNAME, 'password': PASSWORD})
        check('throwaway account registers and signs in', status in (200, 201), f'{status} {raw}')
        member = cookie_of(header)
        if not member:
            print('FAIL  no session cookie was issued')
            report(checks)
            return 1
        status, raw, _ = request(base, '/knowledge-bases', cookie=member)
        check('new account starts with no libraries', json.loads(raw) == [], raw)
        status, raw, _ = request(base, '/conversations', cookie=member)
        check('new account starts with no conversations', json.loads(raw) == [], raw)

        # 3. Isolation from the administrator's rows.
        status, raw, _ = request(base, '/knowledge-bases', cookie=cookie)
        libraries = json.loads(raw) if status == 200 else []
        conversations = json.loads(request(base, '/conversations', cookie=cookie)[1]) if libraries else []
        if libraries and conversations:
            kb, conversation = libraries[0]['id'], conversations[0]['id']
            check('another account cannot list a library',
                  request(base, f'/sources?kb_id={urllib.parse.quote(kb)}', cookie=member)[0] == 404)
            check('another account cannot read a conversation',
                  request(base, f'/conversations/{conversation}', cookie=member)[0] == 404)
            check('another account cannot delete a conversation',
                  request(base, f'/conversations/{conversation}', 'DELETE', cookie=member)[0] == 404)
            check('another account cannot chat in a conversation',
                  request(base, '/chat', 'POST',
                          {'conversation_id': conversation, 'message': 'hi', 'kb_ids': [kb]},
                          cookie=member)[0] == 404)
        else:
            check('administrator has data to isolate (skipped)', True, 'no libraries in this database')
        check('another account cannot reach the administrator API',
              request(base, '/admin/users', cookie=member)[0] == 404)
        # An empty change, so nothing is altered even if the check fails.
        check('another account cannot change server-wide settings',
              request(base, '/settings', 'PATCH', {}, cookie=member)[0] == 403)

        # 4. The administrator sees accounts but no secrets, and can remove one.
        status, raw, _ = request(base, '/admin/users', cookie=cookie)
        roster = json.loads(raw) if status == 200 else []
        check('administrator lists accounts', status == 200 and any(u['username'] == USERNAME for u in roster),
              f'{status} {raw[:120]}')
        check('roster carries no credential material',
              all('password_hash' not in user and 'token_hash' not in user for user in roster))
        target = next((user for user in roster if user['username'] == USERNAME), None)
        check('administrator cannot remove themselves',
              request(base, f'/admin/users/{admin_id}', 'DELETE', cookie=cookie)[0] == 400)
        if target:
            status, raw, _ = request(base, f'/admin/users/{target["id"]}', 'DELETE', cookie=cookie)
            check('administrator removes the account', status == 202, f'{status} {raw}')
            check('the removed account is signed out at once',
                  request(base, '/knowledge-bases', cookie=member)[0] == 401)
    finally:
        cleanup_sessions(args.storage, [admin_digest])
    return report(checks)


def cleanup_sessions(storage, digests):
    """Delete exactly the session rows this script created: it must not leave a usable cookie
    behind, and it must not sign anybody else out."""
    connection = sqlite3.connect(Path(storage) / 'rag.sqlite3')
    try:
        for digest in digests:
            connection.execute('DELETE FROM sessions WHERE token_hash=?', (digest,))
        connection.commit()
    finally:
        connection.close()


def report(checks):
    failed = [name for name, ok, _ in checks if not ok]
    print(f"\n{len(checks) - len(failed)}/{len(checks)} checks passed")
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
