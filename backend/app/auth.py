"""Accounts, password verification, server-side sessions and login throttling.

Everything here is deliberately dependency-free (hashlib/hmac/secrets only): the process runs as
a single uvicorn worker with one SQLite connection, so an external identity provider or a session
cache would add moving parts without adding safety. Passwords are stored as PBKDF2-HMAC-SHA256
with a per-account salt, and the browser only ever holds an opaque token whose SHA-256 digest is
what the database knows, so a leaked database yields no usable session.
"""
import hashlib
import hmac
import secrets
import sys
import time
from datetime import datetime, timezone

from .config import AuthConfigError, password_problem

ALGORITHM = 'pbkdf2_sha256'
SALT_BYTES = 16
TOKEN_BYTES = 32
# A session is extended at most once a day, so an active user never meets a surprise logout and
# durable cookies are not rewritten on every request.
TOUCH_INTERVAL_SECONDS = 24 * 60 * 60
COOKIE_NAME = 'atlas_session'


def hash_password(password, iterations):
    salt = secrets.token_bytes(SALT_BYTES)
    digest = hashlib.pbkdf2_hmac('sha256', password.encode('utf-8'), salt, iterations)
    return f'{ALGORITHM}${iterations}${salt.hex()}${digest.hex()}'


def verify_password(password, stored):
    """Constant-time verification. Any malformed stored value simply fails; it never raises."""
    try:
        algorithm, iterations, salt, digest = stored.split('$')
        if algorithm != ALGORITHM:
            return False
        expected = bytes.fromhex(digest)
        candidate = hashlib.pbkdf2_hmac('sha256', password.encode('utf-8'), bytes.fromhex(salt), int(iterations))
    except (AttributeError, ValueError):
        return False
    return hmac.compare_digest(candidate, expected)


def iterations_of(stored):
    try:
        algorithm, iterations, _salt, _digest = stored.split('$')
        return int(iterations) if algorithm == ALGORITHM else 0
    except (AttributeError, ValueError):
        return 0


def new_token():
    return secrets.token_urlsafe(TOKEN_BYTES)


def token_digest(token):
    return hashlib.sha256(token.encode('utf-8')).hexdigest()


def expires_at(ttl_hours, clock=time.time):
    return datetime.fromtimestamp(clock() + ttl_hours * 3600, timezone.utc).isoformat()


def problem_for(password, username=None):
    return password_problem(password, username)


class Throttle:
    """Failed logins for usernames that do not exist have no row to accumulate on, so they are
    counted in memory. Known accounts lock on their own row (enduring restarts); this only keeps
    anonymous guessing from being free."""

    def __init__(self, max_attempts, lock_seconds, limit=4096):
        self.max_attempts = max_attempts
        self.lock_seconds = lock_seconds
        self.limit = limit
        self.entries = {}

    def locked(self, key, clock=time.time):
        attempts, until = self.entries.get(key, (0, 0))
        return int(until - clock()) if until > clock() else 0

    def fail(self, key, clock=time.time):
        attempts, _until = self.entries.get(key, (0, 0))
        attempts += 1
        self.entries[key] = (attempts, clock() + self.lock_seconds if attempts >= self.max_attempts else 0)
        # Bound the map so a scripted flood of distinct usernames cannot grow it without limit.
        if len(self.entries) > self.limit:
            for stale in [k for k, (_a, until) in self.entries.items() if until and until <= clock()][:self.limit // 4]:
                self.entries.pop(stale, None)

    def clear(self, key):
        self.entries.pop(key, None)


def bootstrap_admin(db, cfg):
    """Create the configured administrator once, and refuse to start on a configuration that
    cannot be honoured. An existing admin's password is never overwritten from the environment:
    a typo in .env must not lock the owner out, and the in-app change is the rotation path."""
    if not cfg.admin_username and not cfg.admin_password:
        return None
    if not cfg.admin_username or not cfg.admin_password:
        raise AuthConfigError('ADMIN_USERNAME and ADMIN_PASSWORD must both be set (or both unset).')
    username = cfg.admin_username.strip()
    existing = db.user_by_username(username)
    if existing and not existing['is_admin']:
        raise AuthConfigError(f'Username {username!r} already exists as a normal account, so it cannot '
                              'become the administrator. Choose another ADMIN_USERNAME.')
    if existing:
        # Verify the configured secret still opens the account (catches a wrong .env early) and
        # upgrade the work factor when PASSWORD_ITERATIONS changed.
        if not verify_password(cfg.admin_password, existing['password_hash']):
            print(f'ADMIN_PASSWORD does not match the stored password of {username!r}; the stored '
                  'password is unchanged. Delete the account to re-seed it from the environment.', flush=True)
        elif iterations_of(existing['password_hash']) != cfg.password_iterations:
            db.set_password(existing['id'], hash_password(cfg.admin_password, cfg.password_iterations))
        db.run('UPDATE users SET is_admin=1 WHERE id=?', (existing['id'],))
        return db.user(existing['id'])
    return db.create_user(username, hash_password(cfg.admin_password, cfg.password_iterations), is_admin=True)


def change_password(db, cfg, user, token_hash, new_password):
    """Self-service rotation: the hash changes, the forced-change flag clears, and every other
    device is signed out. The caller's own session is deliberately left alone."""
    db.set_password(user['id'], hash_password(new_password, cfg.password_iterations))
    db.run('UPDATE users SET must_change_password=0,failed_attempts=0,locked_until=0 WHERE id=?', (user['id'],))
    db.run('DELETE FROM sessions WHERE user_id=? AND token_hash<>?', (user['id'], token_hash))


def reset_password(db, cfg, user_id, new_password):
    """Administrator-initiated reset: the person must choose their own password at next sign-in,
    so a password typed by someone else never stays in use."""
    db.set_password(user_id, hash_password(new_password, cfg.password_iterations))
    db.run('UPDATE users SET must_change_password=1,failed_attempts=0,locked_until=0 WHERE id=?', (user_id,))
    db.delete_user_sessions(user_id)


def touch_due(user, clock=time.time):
    try:
        last_seen = datetime.fromisoformat(user['session_last_seen']).timestamp()
    except (KeyError, TypeError, ValueError):
        return True
    return clock() - last_seen >= TOUCH_INTERVAL_SECONDS


def session_stale(user, clock=time.time):
    """Expiry is stored as a timezone-aware ISO string, so a string comparison is exact and
    avoids parsing on every request."""
    return str(user.get('session_expires_at') or '') <= datetime.now(timezone.utc).isoformat()


def next_expiry(ttl_hours, clock=time.time):
    return datetime.fromtimestamp(clock() + ttl_hours * 3600, timezone.utc).isoformat()


def main(argv=None):
    """Mint a session for a named account straight against the SQLite file.

    Acceptance scripts in `scripts/` drive the HTTP API without credentials. Since every data
    route needs a session, one cookie can be created for them instead of a password being passed
    on a command line and stored in shell history:

        python3 -m app.auth session --storage /app/data --username lqmnkhairulamir

    It prints `atlas_session=<token>`, valid for --ttl-hours (default 1). Run it against a
    database copy with --storage to avoid touching a live one, and treat the output as a
    credential: it grants that account's access until it expires.
    """
    import argparse
    import os
    parser = argparse.ArgumentParser(prog='app.auth')
    parser.add_argument('action', choices=['session'])
    parser.add_argument('--storage', default=os.getenv('STORAGE_DIR', './data'))
    parser.add_argument('--username', required=True)
    parser.add_argument('--ttl-hours', type=float, default=1.0)
    args = parser.parse_args(argv)
    from pathlib import Path
    from .db import DB
    db = DB(Path(args.storage) / 'rag.sqlite3')
    try:
        user = db.user_by_username(args.username)
        if not user:
            print(f'No account named {args.username!r} in this database.', file=sys.stderr)
            return 1
        token = new_token()
        db.create_session(token_digest(token), user['id'], expires_at(args.ttl_hours))
        print(f'{COOKIE_NAME}={token}')
        return 0
    finally:
        db.conn.close()


if __name__ == '__main__':
    sys.exit(main())
