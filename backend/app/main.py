import asyncio
import json
import mimetypes
import time
from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI, HTTPException, Request, Response, UploadFile, File, Form, Query
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, FileResponse, StreamingResponse
from pydantic import BaseModel, Field, ConfigDict
from .auth import (COOKIE_NAME, Throttle, bootstrap_admin, change_password, expires_at, hash_password,
                   new_token, next_expiry, problem_for, reset_password, session_stale, token_digest,
                   touch_due, verify_password)
from .config import Config, SafeError, AuthConfigError
from .db import DB, uid, now, source_view, lock_remaining
from .providers import Providers
from .answering import stream_answer
from .ingestion import Worker
from .security import safe_filename, resolve_public


class Name(BaseModel):
    name: str = Field(min_length=1,max_length=150)
class UrlInput(BaseModel):
    kb_id: str
    url: str = Field(max_length=4096)
class ConversationInput(BaseModel):
    title: str = Field(default='New conversation',max_length=150)
class RenameInput(BaseModel):
    model_config = ConfigDict(extra='forbid')
    title: str = Field(min_length=1,max_length=150)
class Credentials(BaseModel):
    model_config = ConfigDict(extra='forbid')
    username: str = Field(min_length=1,max_length=64)
    password: str = Field(min_length=1,max_length=200)
class PasswordChange(BaseModel):
    model_config = ConfigDict(extra='forbid')
    current_password: str = Field(min_length=1,max_length=200)
    new_password: str = Field(min_length=1,max_length=200)
class PasswordReset(BaseModel):
    model_config = ConfigDict(extra='forbid')
    new_password: str = Field(min_length=1,max_length=200)
class SettingsInput(BaseModel):
    model_config = ConfigDict(extra='forbid')
    jev_enabled: bool | None = None
    top_k: int | None = Field(default=None,ge=1,le=50)
    # Bound is a context/safety ceiling, not a fixed product limit: see MAX_EVIDENCE in the docs.
    max_evidence: int | None = Field(default=None,ge=1,le=40)
class ChatInput(BaseModel):
    conversation_id: str
    message: str = Field(min_length=1,max_length=16000)
    kb_ids: list[str] = Field(max_length=100)
    source_ids: list[str] | None = Field(default=None,max_length=100)
    jev_enabled: bool | None = None


# Paths served without a session. Everything else under /api is denied by default, so a new route
# is private unless it is listed here on purpose. Static frontend assets stay public for the same
# reason: the login screen has to be able to load before anyone holds a session.
PUBLIC_PATHS = {'/api/health', '/api/status', '/api/auth/login', '/api/auth/register', '/api/auth/me'}
MAX_USERNAME_LENGTH = 64

# One home for the accepted upload types. The extension decides the source kind, which in turn
# decides how the worker parses the file (see app/ingestion.py and app/ocr.py). The frontend's
# accept list and the README's file list must stay in step with this table.
UPLOAD_KINDS = {'.pdf':'pdf','.md':'markdown','.markdown':'markdown','.txt':'markdown',
                '.html':'html','.htm':'html',
                '.epub':'epub','.docx':'docx','.pptx':'pptx','.xlsx':'xlsx',
                '.png':'image','.jpg':'image','.jpeg':'image','.webp':'image','.bmp':'image',
                '.tif':'image','.tiff':'image'}
# ZIP-container formats: an extension is a claim, so the container is checked before queueing.
ARCHIVE_MARKERS = {'.epub':'META-INF/container.xml', '.docx':'[Content_Types].xml',
                   '.pptx':'[Content_Types].xml', '.xlsx':'[Content_Types].xml'}


def verify_archive(path, ext, max_entries):
    """Reject a renamed non-archive or a bomb-shaped container before it is ever queued."""
    import zipfile
    try:
        with open(path,'rb') as handle:
            if handle.read(4) != b'PK\x03\x04': raise ValueError()
        with zipfile.ZipFile(path) as archive:
            names = archive.namelist()
            if len(names) > max_entries or ARCHIVE_MARKERS[ext] not in names: raise ValueError()
    except Exception:
        raise SafeError('The uploaded file is not a valid EPUB/Office document.') from None



def create_app(config=None, providers=None, start_worker=True):
    cfg = config or Config()
    cfg.storage.mkdir(parents=True,exist_ok=True)
    db = DB(cfg.storage/'rag.sqlite3')
    providers = providers or Providers(cfg)
    worker = Worker(db,cfg,providers)
    chat_locks = {}
    throttle = Throttle(cfg.login_max_attempts, cfg.login_lock_minutes * 60)
    bootstrapped_admin = bootstrap_admin(db, cfg)
    if bootstrapped_admin:
        # The first administrator adopts everything that predates accounts, once, so an existing
        # library stays reachable instead of becoming invisible to everyone.
        if not db.one('SELECT 1 AS n FROM schema_migrations WHERE version=4'):
            db.run('UPDATE knowledge_bases SET user_id=? WHERE user_id IS NULL', (bootstrapped_admin['id'],))
            db.run('UPDATE conversations SET user_id=? WHERE user_id IS NULL', (bootstrapped_admin['id'],))
            db.run('INSERT OR IGNORE INTO schema_migrations VALUES(4)')
            legacy = db.one('SELECT count(*) AS n FROM sources JOIN knowledge_bases ON knowledge_bases.id=sources.kb_id '
                            'WHERE knowledge_bases.user_id=? AND sources.deleted=0', (bootstrapped_admin['id'],))['n']
            if legacy:
                # Vectors written before this release carry no user_id, so per-user retrieval skips
                # them until the source is reindexed. Reported through /api/admin/overview.
                db.run('INSERT OR REPLACE INTO settings VALUES(?,?)', ('auth_legacy_sources', json.dumps(legacy)))

    def current_user(request):
        user = getattr(request.state, 'user', None)
        if not user:
            raise HTTPException(401, 'Sign in to continue.')
        return user

    def administrator(user):
        if not user['is_admin']:
            # 404 rather than 403: a non-admin should not learn that an admin surface exists.
            raise HTTPException(404, 'Not found.')
        return user

    def cookie_kwargs():
        return {'key': COOKIE_NAME, 'httponly': True, 'samesite': 'lax', 'secure': cfg.session_cookie_secure,
                'path': '/', 'max_age': cfg.session_ttl_hours * 3600}

    def start_session(response, user):
        token = new_token()
        db.create_session(token_digest(token), user['id'], expires_at(cfg.session_ttl_hours))
        response.set_cookie(value=token, **cookie_kwargs())

    def username_problem(username):
        name = str(username).strip()
        if len(name) < 3 or len(name) > MAX_USERNAME_LENGTH:
            return f'Username must be between 3 and {MAX_USERNAME_LENGTH} characters.'
        if not all(c.isalnum() or c in '._-' for c in name):
            return 'Username may contain only letters, digits, dot, underscore and hyphen.'
        return None

    @asynccontextmanager
    async def lifespan(app):
        title_task = None
        if start_worker:
            await worker.start()
            db.purge_expired_sessions()
            # Conversations that predate first-turn titling keep the placeholder forever unless
            # something names them once. The deterministic pass is instant and offline; the model
            # pass only improves on it, so it runs in the background and a slow or missing model
            # never delays start-up.
            from .titling import backfill_titles, upgrade_titles
            summary = backfill_titles(db, cfg)
            if summary['found']:
                print(f"Naming {summary['titled']} of {summary['found']} untitled conversations", flush=True)
            if cfg.backfill_model and cfg.backfill_limit:
                # The deterministic pass just consumed the placeholders, so the ids it wrote are
                # the model pass's work list; without them the model would find nothing to do.
                title_task = asyncio.create_task(
                    upgrade_titles(db, cfg, lambda: providers, cfg.backfill_limit,
                                   conversation_ids=list(summary['titles'])))
        yield
        if title_task and not title_task.done():
            title_task.cancel()
        if title_task:
            await asyncio.gather(title_task, return_exceptions=True)
        await worker.stop()
        db.conn.close()

    app = FastAPI(lifespan=lifespan)
    app.state.db, app.state.worker, app.state.providers = db,worker,providers

    @app.middleware('http')
    async def local_security(request, call_next):
        from urllib.parse import urlsplit
        import os
        host = urlsplit('//'+request.headers.get('host','')).hostname
        configured = {x.strip() for x in os.getenv('ALLOWED_HOSTS','').split(',') if x.strip()}
        # An unset, empty or whitespace-only setting means "local defaults" rather than "deny
        # everything", so a stray blank value cannot lock the workspace out of itself.
        allowed = configured or {'localhost','127.0.0.1','::1','testserver','backend'}
        # Loopback is always acceptable: healthchecks, local tooling and the tunnel connector use
        # it, and rejecting it would make the container report itself unhealthy however
        # ALLOWED_HOSTS is set. This does not weaken DNS-rebinding protection, because a rebound
        # request carries the attacker's domain rather than a loopback literal. INTERNAL_HOSTS
        # adds container/service names reachable only inside the Docker network.
        internal = {x.strip() for x in os.getenv('INTERNAL_HOSTS','').split(',') if x.strip()}
        allowed |= {'localhost','127.0.0.1','::1'} | internal
        if host not in allowed:
            return JSONResponse({'detail':'Unapproved request host.'},status_code=403)
        origin = request.headers.get('origin')
        if request.method not in ('GET','HEAD','OPTIONS') and origin:
            if urlsplit(origin).netloc != request.headers.get('host'):
                return JSONResponse({'detail':'Cross-origin writes are not allowed.'},status_code=403)
        path = request.url.path.rstrip('/') or '/'
        cookie = request.cookies.get(COOKIE_NAME)
        # One indexed lookup per request. A public GET carrying a stale cookie is resolved too (so
        # the login screen can show who is already signed in); it costs nothing else because the
        # default for every other unanswered public path is a 401 without any database work.
        if cookie and (path.startswith('/api') or request.method == 'GET'):
            digest = token_digest(cookie)
            user = db.session_user(digest)
            if user and not session_stale(user):
                request.state.user = user
                request.state.token_hash = digest
                if touch_due(user):
                    db.touch_session(digest, next_expiry(cfg.session_ttl_hours))
        user = getattr(request.state, 'user', None)
        if (path.startswith('/api') and path not in PUBLIC_PATHS and not user):
            return JSONResponse({'detail':'Sign in to continue.'},status_code=401)
        # A password chosen by somebody else is temporary: it unlocks exactly the routes needed to
        # replace it, and nothing else.
        if user and user['must_change_password'] and path.startswith('/api') and path not in (
                '/api/auth/me', '/api/auth/logout', '/api/auth/password'):
            return JSONResponse({'detail':'Password change required.','password_change_required':True},status_code=403)
        try:
            response = await call_next(request)
        except Exception:
            # Prevent ASGI exception logging from exposing provider request objects.
            response = JSONResponse({'detail':'Operation failed. Check server configuration and retry.'},status_code=500)
        if path.startswith('/api/auth/'):
            response.headers['Cache-Control'] = 'no-store'
        response.headers['X-Content-Type-Options']='nosniff'
        response.headers['Referrer-Policy']='no-referrer'
        response.headers.setdefault('Content-Security-Policy',"default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; connect-src 'self'; frame-src 'self' blob:; object-src 'none'; base-uri 'none'; frame-ancestors 'none'")
        return response

    @app.exception_handler(SafeError)
    async def safe_error(request,error):
        return JSONResponse(status_code=400,content={'detail':str(error)})
    @app.exception_handler(RequestValidationError)
    async def validation_error(request,error):
        return JSONResponse(status_code=422,content={'detail':'Invalid request fields.'})
    @app.exception_handler(Exception)
    async def unexpected_error(request,error):
        return JSONResponse(status_code=500,content={'detail':'Operation failed. Check server configuration and retry.'})

    # Ownership is enforced in one place. Every helper answers 404 with today's wording for both
    # "does not exist" and "belongs to somebody else", so no route can be used to discover another
    # account's identifiers, and a source is reachable only through a knowledge base the caller owns.
    def source(id, user):
        row = db.one('''SELECT sources.* FROM sources JOIN knowledge_bases ON knowledge_bases.id=sources.kb_id
                        WHERE sources.id=? AND sources.deleted=0 AND knowledge_bases.user_id=?''', (id, user['id']))
        if not row: raise HTTPException(404,'Source unavailable.')
        return row
    def kb(id, user):
        row = db.one('SELECT * FROM knowledge_bases WHERE id=? AND user_id=?',(id,user['id']))
        if not row: raise HTTPException(404,'Knowledge base unavailable.')
        return row
    def conversation(id, user):
        row = db.one('SELECT * FROM conversations WHERE id=? AND user_id=?',(id,user['id']))
        if not row: raise HTTPException(404,'Conversation unavailable.')
        return row
    def new_source(kb_id,name,kind,url=None,user=None):
        kb(kb_id,user)
        id = uid()
        db.run('INSERT INTO sources(id,kb_id,name,kind,url,status,stage,created_at) VALUES(?,?,?,?,?,?,?,?)',
               (id,kb_id,name,kind,url,'queued','queued',now()))
        root = cfg.storage/'sources'/id
        root.mkdir(parents=True)
        return source(id,user),root

    @app.get('/api/health')
    async def health(): return {'status':'ok'}
    @app.get('/api/status')
    async def status():
        result = await providers.status()
        settings = db.settings(cfg)
        result.update(settings={k:settings[k] for k in ('chat_model','embedding_model','jev_enabled')},
            privacy='Everything runs locally. Originals, OCR, embeddings, and passage text stay on your local PGVector Postgres and llama.cpp servers. When enabled, local D3-Mini receives queries with bounded recent question context and retrieved passage text for relevance reranking; no draft answer is sent. Page images without a text layer are sent only to your local Gemma4 llama.cpp server.')
        return result

    # --- accounts --------------------------------------------------------------------------
    @app.post('/api/auth/register',status_code=201)
    async def register(body: Credentials,response: Response):
        if not cfg.allow_registration: raise HTTPException(403,'Registration is closed on this server.')
        problem = username_problem(body.username)
        if problem: raise HTTPException(400,problem)
        # The policy runs before the duplicate check so an attacker learns nothing about which
        # usernames exist from the shape of the answer.
        problem = problem_for(body.password, body.username)
        if problem: raise HTTPException(400,problem)
        if db.user_by_username(body.username): raise HTTPException(409,'That username is already taken.')
        created = db.create_user(body.username.strip(), hash_password(body.password, cfg.password_iterations))
        start_session(response, created)
        return {'user': db.user_view(created)}

    @app.post('/api/auth/login')
    async def login(body: Credentials,response: Response):
        # Case-insensitive on purpose; the throttle key follows the same normalisation so a
        # differently-cased spelling cannot buy extra attempts.
        key = body.username.strip().lower()
        locked = throttle.locked(key)
        user = db.user_by_username(body.username)
        if user:
            locked = max(locked, lock_remaining(user))
        if locked:
            raise HTTPException(423,f'Too many failed sign-in attempts. Try again in {max(1,locked//60+1)} minute(s).')
        if not user or not verify_password(body.password, user['password_hash']):
            if user:
                attempts = user['failed_attempts'] + 1
                db.note_failure(user['id'], time.time() + cfg.login_lock_minutes*60
                                if attempts >= cfg.login_max_attempts else 0)
            else:
                throttle.fail(key)
            # One generic answer for a wrong password and for an unknown username alike.
            raise HTTPException(401,'Invalid username or password.')
        throttle.clear(key)
        db.clear_failures(user['id'])
        start_session(response, user)
        return {'user': db.user_view(user)}

    @app.post('/api/auth/logout',status_code=204)
    async def logout(request: Request,response: Response):
        token = getattr(request.state,'token_hash',None)
        if token: db.delete_session(token)
        response.delete_cookie(COOKIE_NAME, path='/')
        return None

    @app.get('/api/auth/me')
    async def me(request: Request):
        user = getattr(request.state,'user',None)
        # 401 here is the normal signed-out answer the login screen expects, not an error.
        if not user: raise HTTPException(401,'Sign in to continue.')
        return {'user': db.user_view(user)}

    @app.post('/api/auth/password',status_code=204)
    async def change_own_password(body: PasswordChange,request: Request):
        user = current_user(request)
        if not verify_password(body.current_password, user['password_hash']):
            raise HTTPException(401,'Current password is incorrect.')
        problem = problem_for(body.new_password, user['username'])
        if problem: raise HTTPException(400,problem)
        if verify_password(body.new_password, user['password_hash']):
            raise HTTPException(400,'New password must be different from the current one.')
        change_password(db, cfg, user, request.state.token_hash, body.new_password)
        return None

    # --- administration --------------------------------------------------------------------
    @app.get('/api/admin/users')
    async def admin_users(request: Request):
        administrator(current_user(request))
        return db.list_users()

    @app.get('/api/admin/overview')
    async def admin_overview(request: Request):
        user = administrator(current_user(request))
        row = db.one('SELECT value FROM settings WHERE key=?', ('auth_legacy_sources',))
        return {'legacy_sources': int(json.loads(row['value'])) if row else 0,
                'registration_open': cfg.allow_registration,
                'self': db.user_view(user)}

    @app.delete('/api/admin/users/{id}',status_code=202)
    async def admin_delete_user(id: str,request: Request):
        administrator(current_user(request))
        target = db.user(id)
        if not target: raise HTTPException(404,'User unavailable.')
        if target['id'] == current_user(request)['id']:
            raise HTTPException(400,'You cannot remove your own account.')
        administrators = db.one('SELECT count(*) AS n FROM users WHERE is_admin=1')['n']
        if target['is_admin'] and administrators < 2:
            raise HTTPException(400,'The last administrator account cannot be removed.')
        # Tombstone and enqueue first, then cascade. The durable cleanup queue is already the
        # mechanism that removes local files and Qdrant points, so a large library is deleted
        # over subsequent worker ticks instead of blocking this request.
        sources = db.all('''SELECT sources.id AS id,sources.active_revision AS revision FROM sources
                            JOIN knowledge_bases ON knowledge_bases.id=sources.kb_id
                            WHERE knowledge_bases.user_id=? AND sources.deleted=0''', (id,))
        for row in sources:
            db.run('INSERT OR IGNORE INTO cleanup(source_id,revision) VALUES(?,?)',(row['id'],row['revision']))
            db.update_source(row['id'],deleted=1,status='cancelled',active_revision=0,kb_id=None)
        db.delete_user(id)
        return {'ok':True,'sources_pending_cleanup':len(sources)}

    @app.post('/api/admin/users/{id}/password',status_code=204)
    async def admin_reset_password(id: str,body: PasswordReset,request: Request):
        administrator(current_user(request))
        target = db.user(id)
        if not target: raise HTTPException(404,'User unavailable.')
        problem = problem_for(body.new_password, target['username'])
        if problem: raise HTTPException(400,problem)
        reset_password(db, cfg, id, body.new_password)
        return None

    @app.get('/api/settings')
    async def settings(): return db.settings(cfg)
    @app.patch('/api/settings')
    async def patch_settings(body: SettingsInput,request: Request):
        # These values apply to the whole server, so only an administrator may change them. Everyone
        # can already read them, so this says 403 plainly instead of hiding behind administrator()'s 404.
        if not current_user(request)['is_admin']:
            raise HTTPException(403,'Only an administrator can change these settings.')
        for key,value in body.model_dump(exclude_none=True).items():
            db.run('INSERT OR REPLACE INTO settings VALUES(?,?)',(key,json.dumps(value)))
        return db.settings(cfg)
    @app.get('/api/knowledge-bases')
    async def knowledge_bases(request: Request):
        user = current_user(request)
        return db.all('SELECT id,name,created_at FROM knowledge_bases WHERE user_id=? ORDER BY created_at',(user['id'],))
    @app.post('/api/knowledge-bases')
    async def add_kb(body: Name,request: Request):
        user = current_user(request)
        id = uid()
        db.run('INSERT INTO knowledge_bases(id,name,created_at,user_id) VALUES(?,?,?,?)',(id,body.name.strip(),now(),user['id']))
        return kb(id,user)
    @app.delete('/api/knowledge-bases/{id}')
    async def delete_kb(id: str,request: Request):
        kb(id,current_user(request))
        # Tombstones remain durable; Qdrant points are never visible through retrieval.
        db.run('INSERT OR IGNORE INTO cleanup(source_id) SELECT id FROM sources WHERE kb_id=?',(id,))
        db.run("UPDATE sources SET deleted=1,status='cancelled',active_revision=0 WHERE kb_id=?",(id,))
        # Sources retain their FK and tombstone; hide the KB by removing its sources first.
        db.run('UPDATE sources SET kb_id=NULL WHERE kb_id=?',(id,))
        db.run('DELETE FROM knowledge_bases WHERE id=?',(id,))
        return {'ok':True}
    @app.get('/api/sources')
    async def sources(request: Request,kb_id: str, offset: int=Query(0,ge=0),limit: int=Query(50,ge=1,le=100)):
        kb(kb_id,current_user(request))
        items = db.all('SELECT * FROM sources WHERE kb_id=? AND deleted=0 ORDER BY created_at DESC LIMIT ? OFFSET ?',(kb_id,limit,offset))
        total = db.one('SELECT count(*) AS n FROM sources WHERE kb_id=? AND deleted=0',(kb_id,))['n']
        return {'items':[source_view(x) for x in items],'total':total}
    @app.post('/api/sources/upload',status_code=202)
    async def upload(request: Request,kb_id: str=Form(...),files: list[UploadFile]=File(...)):
        user = current_user(request)
        kb(kb_id,user)
        if len(files)>20: raise SafeError('At most 20 uploads per request.')
        result = []
        for file in files:
            name = safe_filename(file.filename or 'upload')
            ext = Path(name).suffix.lower()
            if ext not in UPLOAD_KINDS: raise SafeError('Unsupported file extension.')
            row,root = new_source(kb_id,name,UPLOAD_KINDS[ext],user=user)
            db.update_source(row['id'],status='uploading',stage='uploading')
            import hashlib
            content_digest=hashlib.sha256()
            size=0
            duplicate=None
            try:
                with (root/'original').open('wb') as target:
                    while data := await file.read(65536):
                        size += len(data)
                        if size>cfg.max_bytes: raise SafeError('Upload exceeds size limit.')
                        content_digest.update(data)
                        target.write(data)
                if not size: raise SafeError('Upload is empty.')
                if row['kind']=='pdf':
                    import fitz
                    try:
                        with fitz.open(root/'original') as doc:
                            if not doc.is_pdf or doc.is_encrypted or len(doc)>cfg.max_pages: raise ValueError()
                    except Exception: raise SafeError('PDF is invalid, encrypted, or exceeds the page limit.') from None
                elif ext in ARCHIVE_MARKERS:
                    # Bound the container the same way Docling's own EPUB backend does, so a
                    # renamed file or a decompression bomb is refused at upload time.
                    verify_archive(root/'original', ext, max(1, cfg.max_pages))
                elif row['kind']=='image':
                    from PIL import Image
                    import os
                    try:
                        with Image.open(root/'original') as image:
                            formats={'.png':'PNG','.jpg':'JPEG','.jpeg':'JPEG','.webp':'WEBP','.bmp':'BMP','.tif':'TIFF','.tiff':'TIFF'}
                            if image.format != formats[ext]: raise ValueError()
                            if image.width*image.height > int(os.getenv('MAX_IMAGE_MEGAPIXELS','40'))*1_000_000: raise ValueError()
                            image.verify()
                    except Exception: raise SafeError('Image is invalid, mismatches its extension, or exceeds pixel limits.') from None
                else:
                    import codecs
                    with (root/'original').open('rb') as original_text:
                        sample=original_text.read(8192)
                    try:
                        if b'\x00' in sample: raise ValueError()
                        codecs.getincrementaldecoder('utf-8-sig')().decode(sample,final=False)
                    except (UnicodeError,ValueError):
                        raise SafeError('Markdown/HTML uploads must contain UTF-8 text, not binary data.') from None
                digest=content_digest.hexdigest()
                duplicate=db.one('SELECT * FROM sources WHERE kb_id=? AND kind=? AND content_hash=? AND deleted=0 AND id<>?',
                    (kb_id,row['kind'],digest,row['id']))
                if not duplicate:
                    # Lazily cover pre-migration originals without delaying UI startup.
                    legacy=db.all("SELECT * FROM sources WHERE kb_id=? AND kind=? AND content_hash IS NULL AND deleted=0 AND id<>? AND status<>'uploading'",(kb_id,row['kind'],row['id']))
                    for candidate in legacy:
                        original=worker.path(candidate)/'original'
                        expected=(cfg.storage.resolve()/'sources'/candidate['id']/'original')
                        if original.is_symlink() or original.resolve()!=expected or not original.is_file() or original.stat().st_size!=size:
                            continue
                        old_digest=hashlib.sha256()
                        with original.open('rb') as previous:
                            while chunk:=previous.read(65536): old_digest.update(chunk)
                        if old_digest.hexdigest()==digest:
                            db.update_source(candidate['id'],content_hash=digest)
                            duplicate=source(candidate['id'],user)
                            break
                if duplicate:
                    # The temporary source was never queued; preserve its tombstone identity.
                    db.update_source(row['id'],deleted=1,status='cancelled',stage='duplicate')
                    worker.remove_local(row['id'])
                else:
                    db.update_source(row['id'],content_hash=digest,status='queued',stage='queued')
            except Exception:
                db.update_source(row['id'],status='error',stage='failed',error='Upload incomplete or exceeds limit.')
                raise
            finally: await file.close()
            result.append(source_view(duplicate or source(row['id'],user)))
        return {'sources':result}
    @app.post('/api/sources/url',status_code=202)
    async def add_url(body: UrlInput,request: Request):
        from urllib.parse import urlsplit, urlunsplit
        user = current_user(request)
        kb(body.kb_id,user)
        await resolve_public(body.url)
        def normalize(raw):
            parsed=urlsplit(raw)
            host=parsed.hostname.encode('idna').decode('ascii').lower()
            if ':' in host: host='['+host+']'
            port=parsed.port
            authority=host if port is None or (parsed.scheme=='http' and port==80) or (parsed.scheme=='https' and port==443) else f'{host}:{port}'
            return urlunsplit((parsed.scheme.lower(),authority,parsed.path or '/',parsed.query,''))
        normalized=normalize(body.url)
        duplicate=db.one("SELECT * FROM sources WHERE kb_id=? AND kind='url' AND normalized_url=? AND deleted=0",(body.kb_id,normalized))
        if not duplicate:
            for candidate in db.all("SELECT * FROM sources WHERE kb_id=? AND kind='url' AND normalized_url IS NULL AND deleted=0",(body.kb_id,)):
                try: same=normalize(candidate['url'])==normalized
                except (ValueError,AttributeError,UnicodeError): same=False
                if same:
                    db.update_source(candidate['id'],normalized_url=normalized)
                    duplicate=source(candidate['id'],user)
                    break
        if duplicate: return source_view(duplicate)
        row,_ = new_source(body.kb_id,normalized[:150],'url',normalized,user=user)
        db.update_source(row['id'],normalized_url=normalized)
        return source_view(source(row['id'],user))
    @app.get('/api/sources/{id}')
    async def get_source(id: str,request: Request): return source_view(source(id,current_user(request)))
    @app.get('/api/sources/{id}/preview')
    async def preview(id: str,request: Request):
        row = source(id,current_user(request))
        root = worker.path(row)
        revision = row['active_revision'] or row['revision']
        cache = root/f'chunks-{revision}.json'
        chunks = json.loads(cache.read_text()) if cache.exists() else []
        artifact_dir = root/f'artifacts-{revision}'
        artifacts = [{'name':p.name,'url':f'/api/sources/{id}/artifacts/{p.name}','kind':'image' if p.suffix.lower() in ('.png','.jpg','.jpeg','.webp') else 'ocr'} for p in sorted(artifact_dir.iterdir()) if p.is_file()] if artifact_dir.exists() else []
        return {'source':source_view(row),'text':'\n\n'.join(f"[Page {x['page']}] " + x['text'] if x.get('page') else x['text'] for x in chunks)[:200000],
                'blocks':[{k:x.get(k) for k in ('text','kind','page','section')} for x in chunks[:200]],
                'artifacts':artifacts,'generated_descriptions':any(x['kind']=='visual_description' for x in chunks)}
    @app.get('/api/sources/{id}/original')
    async def original(id: str,request: Request):
        row=source(id,current_user(request))
        path=worker.path(row)/'original'
        if not path.exists(): raise HTTPException(404,'Original unavailable.')
        # HTML originals are attachments, never rendered under the application origin.
        mime = 'application/pdf' if row['kind']=='pdf' else (mimetypes.guess_type(row['name'])[0] if row['kind']=='image' else 'application/octet-stream')
        return FileResponse(path,filename=safe_filename(row['name']),media_type=mime or 'application/octet-stream',
            content_disposition_type='inline' if row['kind'] in ('pdf','image') else 'attachment',
            headers={'X-Content-Type-Options':'nosniff','Content-Security-Policy':"sandbox; default-src 'none'"})
    @app.get('/api/sources/{id}/artifacts/{name}')
    async def artifact(id: str,name: str,request: Request):
        row=source(id,current_user(request))
        if name != safe_filename(name) or '/' in name or '\\' in name: raise HTTPException(404,'Artifact unavailable.')
        path=worker.path(row)/f"artifacts-{row['active_revision'] or row['revision']}"/name
        if not path.is_file(): raise HTTPException(404,'Artifact unavailable.')
        return FileResponse(path,media_type=mimetypes.guess_type(name)[0] or 'application/octet-stream',
                            headers={'X-Content-Type-Options':'nosniff','Content-Security-Policy':"sandbox; default-src 'none'"})
    @app.post('/api/sources/{id}/retry')
    async def retry(id: str,request: Request):
        user = current_user(request)
        row=source(id,user)
        if row['status'] in ('processing','queued','uploading'): raise HTTPException(409,'Job is already active.')
        db.update_source(id,status='queued',stage='queued',error=None,attempts=0,next_try=0)
        return source_view(source(id,user))
    @app.post('/api/sources/{id}/reindex')
    async def reindex(id: str,request: Request):
        user = current_user(request)
        row=source(id,user)
        if row['status'] in ('processing','queued','uploading'): raise HTTPException(409,'Cancel active job before reindexing.')
        db.update_source(id,revision=row['revision']+1,status='queued',stage='queued',progress=0,checkpoint=0,error=None,attempts=0,next_try=0)
        return source_view(source(id,user))
    @app.post('/api/sources/{id}/cancel')
    async def cancel(id: str,request: Request):
        user = current_user(request)
        source(id,user)
        db.update_source(id,status='cancelled',stage='cancelled')
        return source_view(source(id,user))
    @app.delete('/api/sources/{id}')
    async def delete_source(id: str,request: Request):
        source(id,current_user(request))
        db.run('INSERT OR IGNORE INTO cleanup(source_id) VALUES(?)',(id,))
        db.update_source(id,deleted=1,status='cancelled',active_revision=0)
        return {'ok':True}
    @app.get('/api/conversations')
    async def conversations(request: Request):
        user = current_user(request)
        return db.all('SELECT id,title,created_at,updated_at FROM conversations WHERE user_id=? ORDER BY updated_at DESC',(user['id'],))
    @app.post('/api/conversations')
    async def add_conversation(body: ConversationInput,request: Request):
        user = current_user(request)
        id=uid()
        db.run('INSERT INTO conversations(id,title,created_at,updated_at,user_id) VALUES(?,?,?,?,?)',(id,body.title,now(),now(),user['id']))
        return conversation(id,user)
    @app.get('/api/conversations/{id}')
    async def get_conversation(id: str,request: Request):
        row=conversation(id,current_user(request))
        messages=db.all('SELECT id,role,content,status,citations,created_at FROM messages WHERE conversation_id=? ORDER BY created_at',(id,))
        for m in messages:
            if m['status']=='streaming': m['status']='interrupted'
            m['citations']=json.loads(m['citations'])
        return {'id':id,'title':row['title'],'messages':messages}
    @app.patch('/api/conversations/{id}')
    async def rename_conversation(id: str, body: RenameInput,request: Request):
        user = current_user(request)
        conversation(id,user)
        title=body.title.strip()
        if not title: raise HTTPException(400,'Conversation title cannot be blank.')
        # Renaming is a title-only change: messages and list ordering stay untouched.
        db.run('UPDATE conversations SET title=? WHERE id=?',(title,id))
        return conversation(id,user)
    @app.delete('/api/conversations/{id}')
    async def delete_conversation(id: str,request: Request):
        conversation(id,current_user(request))
        if chat_locks.get(id,asyncio.Lock()).locked(): raise HTTPException(409,'Conversation is streaming.')
        db.run('DELETE FROM conversations WHERE id=?',(id,))
        return {'ok':True}

    @app.post('/api/chat')
    async def chat(body: ChatInput,request: Request):
        user = current_user(request)
        conversation(body.conversation_id,user)
        lock=chat_locks.setdefault(body.conversation_id,asyncio.Lock())
        if lock.locked(): raise HTTPException(409,'Conversation is already streaming.')
        for id in body.kb_ids: kb(id,user)
        for id in body.source_ids or []:
            row=source(id,user)
            if row['kb_id'] not in body.kb_ids: raise HTTPException(400,'Source does not belong to selected knowledge bases.')
        await lock.acquire()
        db.message(body.conversation_id,'user',body.message)
        message_id=db.message(body.conversation_id,'assistant',status='streaming')
        return StreamingResponse(stream_answer(body,request,cfg,db,providers,worker,message_id,lock,user['id']),media_type='text/event-stream',headers={'Cache-Control':'no-cache','X-Accel-Buffering':'no'})

    @app.get('/{path:path}')
    async def frontend(path: str):
        if path.startswith('api/') or path=='api': raise HTTPException(404,'API route unavailable.')
        root=cfg.frontend.resolve()
        requested=(root/path).resolve()
        if requested.is_relative_to(root) and requested.is_file(): return FileResponse(requested)
        index=root/'index.html'
        if index.is_file(): return FileResponse(index)
        return JSONResponse({'detail':'Frontend build is not available; backend is running.'},status_code=404)
    return app

app=create_app()
