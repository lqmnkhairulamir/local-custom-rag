import sqlite3
import json
import uuid
import time
from datetime import datetime, timezone
from pathlib import Path


def now():
    return datetime.now(timezone.utc).isoformat()


def seconds(value):
    """ISO timestamps are stored as text; comparisons need real seconds."""
    return datetime.fromisoformat(value).timestamp()


def uid():
    return str(uuid.uuid4())


class DB:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute('PRAGMA journal_mode=WAL')
        self.conn.execute('PRAGMA foreign_keys=ON')
        self.conn.executescript('''
        CREATE TABLE IF NOT EXISTS schema_migrations(version INTEGER PRIMARY KEY);
        CREATE TABLE IF NOT EXISTS knowledge_bases(id TEXT PRIMARY KEY,name TEXT,created_at TEXT);
        CREATE TABLE IF NOT EXISTS sources(id TEXT PRIMARY KEY,kb_id TEXT REFERENCES knowledge_bases(id),name TEXT,kind TEXT,url TEXT,status TEXT,stage TEXT,progress REAL DEFAULT 0,error TEXT,chunk_count INTEGER DEFAULT 0,created_at TEXT,revision INTEGER DEFAULT 1,active_revision INTEGER DEFAULT 0,checkpoint INTEGER DEFAULT 0,attempts INTEGER DEFAULT 0,next_try REAL DEFAULT 0,deleted INTEGER DEFAULT 0);
        CREATE TABLE IF NOT EXISTS conversations(id TEXT PRIMARY KEY,title TEXT,created_at TEXT,updated_at TEXT);
        CREATE TABLE IF NOT EXISTS messages(id TEXT PRIMARY KEY,conversation_id TEXT REFERENCES conversations(id) ON DELETE CASCADE,role TEXT,content TEXT,status TEXT,citations TEXT,created_at TEXT);
        CREATE TABLE IF NOT EXISTS settings(key TEXT PRIMARY KEY,value TEXT);
        CREATE TABLE IF NOT EXISTS cleanup(source_id TEXT,revision INTEGER DEFAULT 0,attempts INTEGER DEFAULT 0,next_try REAL DEFAULT 0,PRIMARY KEY(source_id,revision));
        CREATE TABLE IF NOT EXISTS users(id TEXT PRIMARY KEY,username TEXT NOT NULL,username_key TEXT NOT NULL UNIQUE,password_hash TEXT NOT NULL,is_admin INTEGER DEFAULT 0,must_change_password INTEGER DEFAULT 0,failed_attempts INTEGER DEFAULT 0,locked_until REAL DEFAULT 0,created_at TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS sessions(token_hash TEXT PRIMARY KEY,user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,created_at TEXT NOT NULL,expires_at TEXT NOT NULL,last_seen TEXT NOT NULL);
        CREATE INDEX IF NOT EXISTS sessions_user ON sessions(user_id);
        INSERT OR IGNORE INTO schema_migrations VALUES(1);
        INSERT OR IGNORE INTO schema_migrations VALUES(2);
        ''')
        # Additive migration supports existing durable databases without resetting jobs.
        columns = {r['name'] for r in self.conn.execute('PRAGMA table_info(sources)')}
        if 'content_hash' not in columns:
            self.conn.execute('ALTER TABLE sources ADD COLUMN content_hash TEXT')
        if 'normalized_url' not in columns:
            self.conn.execute('ALTER TABLE sources ADD COLUMN normalized_url TEXT')
        self.conn.executescript('''
        CREATE UNIQUE INDEX IF NOT EXISTS source_content_dedup ON sources(kb_id,kind,content_hash) WHERE deleted=0 AND content_hash IS NOT NULL;
        CREATE UNIQUE INDEX IF NOT EXISTS source_url_dedup ON sources(kb_id,normalized_url) WHERE deleted=0 AND normalized_url IS NOT NULL;
        INSERT OR IGNORE INTO schema_migrations VALUES(3);
        ''')
        # Ownership is additive: pre-auth rows keep NULL user_id and stay invisible until the
        # one-time migration in main.py stamps them, so no existing library is ever guessed at.
        for table in ('knowledge_bases', 'conversations'):
            fields = {r['name'] for r in self.conn.execute(f'PRAGMA table_info({table})')}
            if 'user_id' not in fields:
                self.conn.execute(f'ALTER TABLE {table} ADD COLUMN user_id TEXT REFERENCES users(id) ON DELETE CASCADE')
        self.conn.executescript('''
        CREATE INDEX IF NOT EXISTS knowledge_bases_user ON knowledge_bases(user_id);
        CREATE INDEX IF NOT EXISTS conversations_user ON conversations(user_id);
        ''')
        self.run("UPDATE sources SET status='queued' WHERE status='processing' AND deleted=0")
        self.run("UPDATE sources SET status='error',stage='failed',error='Upload interrupted. Upload the original again.' WHERE status='uploading' AND deleted=0")
        self.run("UPDATE messages SET status='interrupted' WHERE status='streaming'")

    def run(self, sql, args=()):
        cursor = self.conn.execute(sql, args)
        self.conn.commit()
        return cursor

    def all(self, sql, args=()):
        return [dict(r) for r in self.conn.execute(sql, args).fetchall()]

    def one(self, sql, args=()):
        rows = self.all(sql, args)
        return rows[0] if rows else None

    def source(self, id):
        return self.one('SELECT * FROM sources WHERE id=? AND deleted=0', (id,))

    def update_source(self, id, **fields):
        self.run('UPDATE sources SET '+','.join(k+'=?' for k in fields)+' WHERE id=? AND deleted=0', (*fields.values(), id))

    def settings(self, cfg):
        import os
        defaults = dict(chat_model=cfg.chat_model, embedding_model=cfg.embedding_model,
                        jev_enabled=os.getenv('JEV_ENABLED', 'true').lower() == 'true',
                        top_k=int(os.getenv('TOP_K', '12')), max_evidence=int(os.getenv('MAX_EVIDENCE', '6')),
                        # Read-only: naming conversations is a server setting, not a browser one.
                        # It also tells a client whether this build names conversations at all.
                        auto_title=bool(getattr(cfg, 'auto_title', True)))
        defaults.update({r['key']: json.loads(r['value']) for r in self.all('SELECT * FROM settings') if r['key'] in defaults})
        return defaults

    def message(self, cid, role, content='', status='complete', citations=None):
        id = uid()
        self.run('INSERT INTO messages VALUES(?,?,?,?,?,?,?)', (id,cid,role,content,status,json.dumps(citations or []),now()))
        self.run('UPDATE conversations SET updated_at=? WHERE id=?', (now(),cid))
        return id

    # --- accounts and sessions -------------------------------------------------------------
    # Usernames are compared case-insensitively through username_key; the display form keeps the
    # casing the person chose at registration.
    def user_by_username(self, username):
        return self.one('SELECT * FROM users WHERE username_key=?', (str(username).strip().lower(),))

    def user(self, id):
        return self.one('SELECT * FROM users WHERE id=?', (id,))

    def create_user(self, username, password_hash, is_admin=False, must_change_password=False):
        id = uid()
        self.run('INSERT INTO users(id,username,username_key,password_hash,is_admin,must_change_password,created_at) VALUES(?,?,?,?,?,?,?)',
                 (id, username.strip(), username.strip().lower(), password_hash, 1 if is_admin else 0,
                  1 if must_change_password else 0, now()))
        return self.user(id)

    def set_password(self, id, password_hash):
        self.run('UPDATE users SET password_hash=? WHERE id=?', (password_hash, id))

    def note_failure(self, id, locked_until):
        self.run('UPDATE users SET failed_attempts=failed_attempts+1,locked_until=? WHERE id=?', (locked_until, id))

    def clear_failures(self, id):
        self.run('UPDATE users SET failed_attempts=0,locked_until=0 WHERE id=?', (id,))

    def create_session(self, token_hash, user_id, expires_at):
        stamp = now()
        self.run('INSERT INTO sessions VALUES(?,?,?,?,?)', (token_hash, user_id, stamp, expires_at, stamp))

    def session_user(self, token_hash):
        return self.one('''SELECT u.*,s.expires_at AS session_expires_at,s.last_seen AS session_last_seen
                           FROM sessions s JOIN users u ON u.id=s.user_id WHERE s.token_hash=?''', (token_hash,))

    def touch_session(self, token_hash, expires_at):
        self.run('UPDATE sessions SET expires_at=?,last_seen=? WHERE token_hash=?', (expires_at, now(), token_hash))

    def delete_session(self, token_hash):
        self.run('DELETE FROM sessions WHERE token_hash=?', (token_hash,))

    def delete_user_sessions(self, user_id):
        self.run('DELETE FROM sessions WHERE user_id=?', (user_id,))

    def purge_expired_sessions(self):
        self.run('DELETE FROM sessions WHERE expires_at<?', (now(),))

    def counts(self, user_id):
        """Ownership is derived, never duplicated: sources are counted through their knowledge base."""
        def scalar(sql):
            row = self.one(sql, (user_id,))
            return row['n'] if row else 0
        return {'kb_count': scalar('SELECT count(*) AS n FROM knowledge_bases WHERE user_id=?'),
                'conversation_count': scalar('SELECT count(*) AS n FROM conversations WHERE user_id=?'),
                'source_count': scalar('''SELECT count(*) AS n FROM sources
                                          JOIN knowledge_bases ON knowledge_bases.id=sources.kb_id
                                          WHERE knowledge_bases.user_id=? AND sources.deleted=0''')}

    def user_view(self, row):
        return {'id': row['id'], 'username': row['username'], 'is_admin': bool(row['is_admin']),
                'must_change_password': bool(row['must_change_password']), 'created_at': row['created_at']}

    def list_users(self):
        rows = self.all('SELECT * FROM users ORDER BY is_admin DESC,created_at')
        return [{**self.user_view(r), **self.counts(r['id'])} for r in rows]

    def delete_user(self, id):
        self.run('DELETE FROM users WHERE id=?', (id,))


def lock_remaining(user, clock=time.time):
    """Seconds until an active lockout expires, or 0 when the account is usable. Failed attempts
    and the lock window live on the row so a restart cannot clear an active lockout."""
    if not user or not user['locked_until'] or user['locked_until'] <= clock():
        return 0
    return int(user['locked_until'] - clock())


SOURCE_FIELDS = ('id','kb_id','name','kind','url','status','stage','progress','error','chunk_count','created_at')
def source_view(row):
    return {k: row[k] for k in SOURCE_FIELDS}
