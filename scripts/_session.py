"""Session cookies for the HTTP and browser acceptance scripts.

Every `/api` data route requires a signed-in account. Instead of passing a password on a command
line, this helper mints a short-lived session directly in the SQLite file the app uses. That file
lives in a Docker volume, so the helper runs inside the app container:

    docker compose exec -T chatbot python - < scripts/_session.py
    docker compose exec -T chatbot python - --username alice < scripts/_session.py

The other scripts call `session()`, which does this for them. The session acts as the first
administrator unless a username is given, and expires after an hour. Treat the printed cookie as a
credential: it grants that account's access until it expires.
"""
import argparse
import hashlib
import os
import secrets
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

DEFAULT_STORAGE = os.getenv('STORAGE_DIR', '/app/data')
COOKIE_NAME = 'atlas_session'


def cookie(storage=DEFAULT_STORAGE, username=None, ttl_hours=1.0):
    """Create a session row and return `name=value`, or None when no account can be used."""
    path = Path(storage) / 'rag.sqlite3'
    if not path.is_file():
        return None
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    try:
        if username:
            account = connection.execute('SELECT * FROM users WHERE username_key=?',
                                         (username.strip().lower(),)).fetchone()
        else:
            account = connection.execute('SELECT * FROM users WHERE is_admin=1 ORDER BY created_at LIMIT 1').fetchone()
            account = account or connection.execute('SELECT * FROM users ORDER BY created_at LIMIT 1').fetchone()
        if not account:
            return None
        token = secrets.token_urlsafe(32)
        stamp = time.strftime('%Y-%m-%dT%H:%M:%S+00:00', time.gmtime())
        expiry = time.strftime('%Y-%m-%dT%H:%M:%S+00:00', time.gmtime(time.time() + ttl_hours * 3600))
        connection.execute('INSERT INTO sessions VALUES(?,?,?,?,?)',
                           (hashlib.sha256(token.encode()).hexdigest(), account['id'], stamp, expiry, stamp))
        connection.commit()
        return f'{COOKIE_NAME}={token}'
    finally:
        connection.close()


def session():
    """A cookie for scripts run on the host: RAG_SESSION when set, otherwise minted in the container."""
    given = os.getenv('RAG_SESSION', '').strip()
    if given:
        return given
    here = Path(__file__).resolve()
    result = subprocess.run(['docker', 'compose', 'exec', '-T', 'chatbot', 'python', '-'], cwd=here.parent.parent,
                            input=here.read_bytes(), capture_output=True, timeout=60)
    value = result.stdout.decode().strip()
    if result.returncode or not value.startswith(COOKIE_NAME + '='):
        raise SystemExit('Could not create a session. Start the app first (docker compose up -d), or set '
                         f'RAG_SESSION to "{COOKIE_NAME}=<token>".\n' + result.stderr.decode(errors='replace').strip())
    return value


def browser_cookie(url):
    """The same session in the form Playwright's `context.add_cookies` expects."""
    name, value = session().split('=', 1)
    return {'name': name, 'value': value, 'url': url, 'httpOnly': True, 'sameSite': 'Lax'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--storage', default=DEFAULT_STORAGE, help='directory holding rag.sqlite3')
    parser.add_argument('--username', default=None, help='account to act as (default: the administrator)')
    parser.add_argument('--ttl-hours', type=float, default=1.0)
    args = parser.parse_args()
    value = cookie(args.storage, args.username, args.ttl_hours)
    if not value:
        print(f'No usable account in {Path(args.storage) / "rag.sqlite3"}.', file=sys.stderr)
        return 1
    print(value)
    return 0


if __name__ == '__main__':
    sys.exit(main())
