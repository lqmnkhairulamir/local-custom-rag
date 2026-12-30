import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document
from app.config import Config, SafeError
from app.db import DB,uid,now
from app.security import safe_filename,public_ip,resolve_public,PinnedResolver
from app.ingestion import Worker,text_sections,chunks_from_blocks,point_id,atomic_json
from app.providers import OllamaScheduler
from app.main import create_app


class FakeProviders:
    def __init__(self):
        self.scheduler=OllamaScheduler()
        self.rerank_calls=[]
        self.chat_calls=[]
        self.relevance={}
        self.relevance_min=.45
        self.points=[]
        self.hits=[]
        self.retrieves=[]
        self.fail=False
        self.chat=self
        self.generated_title='Office hours and closings'
        self.title_fails=False
    async def generate_title(self,question,answer=None):
        if self.title_fails: raise SafeError('Title model unavailable.')
        return self.generated_title
    async def status(self):
        return {k:{'ready':False,'detail':'unconfigured'} for k in ('ollama','qdrant','jev','ocr')}
    async def embed(self,texts,chat=False): return [[1.,0.,0.] for _ in texts]
    async def upsert(self,points):
        if self.fail: raise SafeError('Qdrant unavailable.')
        self.points.extend(points)
    async def retrieve(self,q,active,top_k,user_id=None):
        # The owner is recorded so a test can prove retrieval is filtered per account.
        self.retrieves.append((q,[s['id'] for s in active],top_k,user_id))
        return self.hits
    async def rerank(self,query,candidates):
        candidates=list(candidates)
        self.rerank_calls.append((query,candidates))
        ranked=[(doc,cosine,self.relevance.get(doc.page_content,.9)) for doc,cosine in candidates]
        return sorted((item for item in ranked if item[2]>=self.relevance_min),
                      key=lambda item:item[2],reverse=True)
    async def check_answer(self,query,evidence,draft):
        raise AssertionError('Jev answer checking has been removed')
    async def astream(self,messages):
        self.chat_calls.append(messages)
        yield SimpleNamespace(content='Grounded answer [S1]')
    async def delete_points(self,id,revision=0): pass

@pytest.fixture
def setup(tmp_path):
    cfg=Config(storage=tmp_path/'data',frontend=tmp_path/'dist',llama_decision_url='',pgvector_dsn='')
    providers=FakeProviders()
    app=create_app(cfg,providers,start_worker=False)
    with TestClient(app) as client:
        # Every data route is authenticated, so the fixture signs one ordinary account in and
        # returns a client that carries its cookie. Auth-specific tests use anonymous clients.
        register(client,'tester','CorrectHorse1')
        yield cfg,providers,app,client


def register(client,username,password):
    response=client.post('/api/auth/register',json={'username':username,'password':password})
    assert response.status_code==201, response.text
    return response.json()['user']


def signed_in_user(db,client):
    """The account behind a client's session cookie, for helpers that seed rows directly."""
    from app.auth import COOKIE_NAME, token_digest
    token=client.cookies.get(COOKIE_NAME)
    return db.session_user(token_digest(token)) if token else None


def make_admin(app,client):
    """Promote the fixture's ordinary account, for tests that change server-wide settings."""
    app.state.db.run('UPDATE users SET is_admin=1 WHERE id=?',(own(app,client),))


def own(app,client):
    """The signed-in account's id, so seeded rows belong to whoever the client is."""
    return signed_in_user(app.state.db,client)['id']


def add_source(db,cfg,kind='markdown',user_id=None):
    kb=uid(); id=uid()
    owner=user_id if user_id is not None else getattr(db,'test_user',None)
    db.run('INSERT INTO knowledge_bases(id,name,created_at,user_id) VALUES(?,?,?,?)',(kb,'KB',now(),owner))
    db.run('INSERT INTO sources(id,kb_id,name,kind,status,stage,created_at) VALUES(?,?,?,?,?,?,?)',(id,kb,'test.md',kind,'queued','queued',now()))
    root=cfg.storage/'sources'/id
    root.mkdir(parents=True)
    (root/'original').write_text('# Heading\n\nGrounded source content.')
    return db.source(id)

@pytest.mark.parametrize('ip',['127.0.0.1','10.0.0.1','169.254.169.254','::1','fc00::1','::ffff:127.0.0.1','224.0.0.1'])
def test_private_ip(ip): assert not public_ip(ip)

def test_public_ip(): assert public_ip('8.8.8.8')
def test_filename(): assert safe_filename('../../unsafe\\hello<>.pdf')=='hello__.pdf'
@pytest.mark.parametrize('url',['file:///etc/passwd','http://user:password@example.com','http://localhost','http://127.0.0.1','https://example.com:8080'])
async def test_reject_unsafe_url(url):
    with pytest.raises(SafeError): await resolve_public(url)
async def test_pinned_resolver():
    resolver=PinnedResolver('example.com',['8.8.8.8'])
    assert (await resolver.resolve('example.com',443))[0]['host']=='8.8.8.8'
    with pytest.raises(OSError): await resolver.resolve('attacker.com')

def test_sections():
    sections=text_sections('# Intro\nhello\n# More\nworld','markdown')
    assert [x['section'] for x in sections]==['Intro','More']
    html=text_sections('<h1>Heading</h1><script>bad</script><p>Good</p>','html')
    assert html[0]['text']=='Good' and html[0]['section']=='Heading'

def test_chunks_provenance():
    chunks=chunks_from_blocks([{'text':'abc '*1000,'kind':'ocr','page':3,'section':'Heading','bbox':[1,2,3,4]}])
    assert len(chunks)>1 and all(x['page']==3 and x['bbox']==[1,2,3,4] for x in chunks)
    assert point_id('x',1,0)==point_id('x',1,0)
    assert point_id('x',1,0)!=point_id('x',2,0)

def test_ocr_character_noise_is_not_indexed():
    # Scanned illustrations yield stray glyphs; indexing them floods retrieval with unusable
    # evidence and makes every draft look unsupported to the answer checker.
    blocks=[{'text':noise,'kind':'ocr','page':1,'section':None} for noise in
            ('A','-','=','_','yy','==','———','*','.',"Author:")]
    blocks.append({'text':'The Atlas library opens at 9 AM on weekdays.','kind':'ocr','page':2,'section':None})
    blocks.append({'text':'Timeline of the Prophets mentioned in this book','kind':'ocr','page':3,'section':None})
    kept=chunks_from_blocks(blocks)
    assert [c['page'] for c in kept]==[2,3]
    # Genuine short text sources must still be indexable.
    assert chunks_from_blocks([{'text':'Hi there friend','kind':'text','page':None,'section':None}])
    assert chunks_from_blocks([{'text':'Author:','kind':'text','page':None,'section':None}])

def test_contract_crud(setup):
    cfg,p,app,c=setup
    assert c.get('/api/health').json()=={'status':'ok'}
    assert c.get('/api/status').status_code==200
    assert c.post('/api/knowledge-bases',json={'name':'KB'},headers={'Origin':'http://attacker.invalid'}).status_code==403
    kb=c.post('/api/knowledge-bases',json={'name':'KB'}).json()
    response=c.post('/api/sources/upload',data={'kb_id':kb['id']},files=[('files',('../../doc.md',b'# Head\nHello world','text/markdown'))])
    assert response.status_code==202
    source=response.json()['sources'][0]
    assert source['name']=='doc.md'
    id=source['id']
    assert c.get('/api/sources',params={'kb_id':kb['id']}).json()['total']==1
    assert c.get(f'/api/sources/{id}/original').status_code==200
    assert c.get(f'/api/sources/{id}/preview').status_code==200
    assert c.post(f'/api/sources/{id}/cancel').json()['status']=='cancelled'
    assert c.post(f'/api/sources/{id}/retry').json()['status']=='queued'
    assert c.patch('/api/settings',json={'chat_model':'bad'}).status_code==422
    assert c.delete(f'/api/sources/{id}').status_code==200
    assert c.get(f'/api/sources/{id}').status_code==404
    assert app.state.db.one('SELECT * FROM cleanup WHERE source_id=?',(id,))

def test_conversation_rename(setup):
    cfg,p,app,c=setup
    older=c.post('/api/conversations',json={'title':'Older'}).json()
    newer=c.post('/api/conversations',json={'title':'Newer'}).json()
    before=[row['id'] for row in c.get('/api/conversations').json()]
    assert before==[newer['id'],older['id']]
    renamed=c.patch(f"/api/conversations/{older['id']}",json={'title':'  Renamed title  '})
    assert renamed.status_code==200 and renamed.json()['title']=='Renamed title'
    detail=c.get(f"/api/conversations/{older['id']}").json()
    assert detail['title']=='Renamed title' and detail['messages']==[]
    # A title-only change must not reorder a list ordered by recent activity.
    listed=c.get('/api/conversations').json()
    assert [row['id'] for row in listed]==before
    assert listed[1]['title']=='Renamed title'
    assert listed[1]['updated_at']==renamed.json()['updated_at']
    for bad,status in (({'title':'   '},400),({'title':''},422),({'title':'x'*151},422),({'title':'ok','extra':1},422)):
        assert c.patch(f"/api/conversations/{older['id']}",json=bad).status_code==status,bad
    assert c.patch('/api/conversations/does-not-exist',json={'title':'ok'}).status_code==404
    assert c.get(f"/api/conversations/{older['id']}").json()['title']=='Renamed title'
    assert c.delete(f"/api/conversations/{older['id']}").status_code==200

async def test_ingestion_activation_and_reindex(tmp_path):
    cfg=Config(storage=tmp_path)
    db=DB(tmp_path/'rag.db'); p=FakeProviders(); worker=Worker(db,cfg,p)
    row=add_source(db,cfg)
    await worker.ingest(row)
    ready=db.source(row['id'])
    assert ready['status']=='ready' and ready['active_revision']==1
    assert p.points[0]['payload']['metadata']['section']=='Heading'
    db.update_source(row['id'],revision=2,status='queued',checkpoint=0)
    p.fail=True
    with pytest.raises(SafeError): await worker.ingest(db.source(row['id']))
    assert db.source(row['id'])['active_revision']==1
    p.fail=False
    await worker.ingest(db.source(row['id']))
    assert db.source(row['id'])['active_revision']==2
    assert db.one('SELECT * FROM cleanup WHERE source_id=?',(row['id'],))['revision']==1
    db.conn.close()

async def test_cancel_hides_deleted(tmp_path):
    cfg=Config(storage=tmp_path); db=DB(tmp_path/'rag.db'); p=FakeProviders(); w=Worker(db,cfg,p)
    row=add_source(db,cfg)
    db.update_source(row['id'],deleted=1)
    assert not w.current(row)
    await w.ingest(row)
    assert not p.points

async def test_restart_checkpoint(tmp_path):
    cfg=Config(storage=tmp_path); db=DB(tmp_path/'rag.db'); p=FakeProviders(); w=Worker(db,cfg,p)
    row=add_source(db,cfg)
    cache=w.path(row)/'chunks-1.json'
    atomic_json(cache,[{'text':str(i),'kind':'text','page':None,'section':None} for i in range(12)])
    db.update_source(row['id'],checkpoint=8,status='processing')
    db.conn.close()
    db=DB(tmp_path/'rag.db'); w=Worker(db,cfg,p)
    assert db.source(row['id'])['status']=='queued'
    await w.ingest(db.source(row['id']))
    assert len(p.points)==4 and p.points[0]['id']==point_id(row['id'],1,8)


def test_missing_jev_sse(setup):
    cfg,p,app,c=setup
    conv=c.post('/api/conversations',json={}).json()
    response=c.post('/api/chat',json={'conversation_id':conv['id'],'message':'Question','kb_ids':[],'jev_enabled':True})
    assert 'event: error' in response.text and 'LLAMA_DECISION_URL' in response.text
    messages=c.get('/api/conversations/'+conv['id']).json()['messages']
    assert messages[-1]['status']=='error'


def test_grounded_sse(setup):
    cfg,p,app,c=setup
    row=add_source(app.state.db,cfg,user_id=own(app,c))
    app.state.db.update_source(row['id'],active_revision=1,status='ready')
    p.hits=[(Document(page_content='Facts',metadata={'source_id':row['id'],'revision':1,'name':'test.md','kind':'text','page':3,'section':'Heading'}),.9)]
    conv=c.post('/api/conversations',json={}).json()
    response=c.post('/api/chat',json={'conversation_id':conv['id'],'message':'Question','kb_ids':[row['kb_id']],'jev_enabled':False})
    assert 'event: token' in response.text and 'event: citations' in response.text and 'event: complete' in response.text
    messages=c.get('/api/conversations/'+conv['id']).json()['messages']
    assert messages[-1]['citations'][0]['page']==3
    assert messages[-1]['content']=='Grounded answer [S1]'

def test_citation_stream_split_and_unknown():
    from app.citations import CitationStream
    stream=CitationStream(['S1'])
    assert stream.feed('Fact [S')=='Fact '
    assert stream.feed('1] and [S99]')=='[S1] and [unverified citation]'
    assert stream.feed('[unfinished')==''
    assert stream.feed('',final=True)=='[unfinished'

def test_citation_stream_grouped_markers():
    from app.citations import CitationStream
    stream=CitationStream(['S1','S2'])
    assert stream.feed('Both [S1, S2] agree.')=='Both [S1, S2] agree.'
    assert stream.feed('Invented [S1, S99] reference.')=='Invented [unverified citation] reference.'
    assert stream.feed('Markdown [link](http://example.com) intact.')=='Markdown [link](http://example.com) intact.'
    assert stream.feed('Repeat [S2; S2] dedupes.')=='Repeat [S2] dedupes.'
    assert CitationStream.used('Claims [S1, S2] and [S3].')=={'S1','S2','S3'}
    assert CitationStream.used('Bare S9 outside brackets is ignored.')==set()
    split=CitationStream(['S1','S2'])
    assert split.feed('Grouped [S1,')=='Grouped '
    assert split.feed(' S2] done')=='[S1, S2] done'

def test_grouped_markers_persist_citations(setup):
    cfg,p,app,c=setup
    row=add_source(app.state.db,cfg,user_id=own(app,c))
    app.state.db.update_source(row['id'],active_revision=1,status='ready')
    p.hits=[(Document(page_content='Facts',metadata={'source_id':row['id'],'revision':1,'name':'test.md','kind':'text','page':3,'section':'Heading'}),.9)]
    async def grouped(messages):
        from types import SimpleNamespace
        yield SimpleNamespace(content='Grouped answer [S1')
        yield SimpleNamespace(content='].')
    p.astream=grouped
    conv=c.post('/api/conversations',json={}).json()
    response=c.post('/api/chat',json={'conversation_id':conv['id'],'message':'Question','kb_ids':[row['kb_id']],'jev_enabled':False})
    assert 'event: complete' in response.text
    saved=c.get('/api/conversations/'+conv['id']).json()['messages'][-1]
    assert saved['content']=='Grouped answer [S1].'
    assert [x['id'] for x in saved['citations']]==['S1']

async def test_mixed_dns_blocked(monkeypatch):
    import socket
    loop=asyncio.get_running_loop()
    async def fake_dns(*args,**kwargs):
        return [(socket.AF_INET,socket.SOCK_STREAM,6,'',('8.8.8.8',80)),
                (socket.AF_INET,socket.SOCK_STREAM,6,'',('127.0.0.1',80))]
    monkeypatch.setattr(loop,'getaddrinfo',fake_dns)
    with pytest.raises(SafeError): await resolve_public('http://example.com')

async def test_fetch_redirect_rechecks_and_limits(monkeypatch):
    from app import security
    urls=[]
    async def resolve(url):
        urls.append(url)
        if 'private' in url: raise SafeError('Blocked redirect')
        return 'example.com',80,['8.8.8.8']
    class Content:
        async def iter_chunked(self,size):
            yield b'x'*20
    class Response:
        status=302
        headers={'Location':'http://private/'}
        content_length=None
        content=Content()
        async def __aenter__(self): return self
        async def __aexit__(self,*args): pass
    class Session:
        def __init__(self,**kwargs): pass
        async def __aenter__(self): return self
        async def __aexit__(self,*args): pass
        def get(self,*args,**kwargs): return Response()
    monkeypatch.setattr(security,'resolve_public',resolve)
    monkeypatch.setattr(security.aiohttp,'TCPConnector',lambda **kwargs:None)
    monkeypatch.setattr(security.aiohttp,'ClientSession',Session)
    with pytest.raises(SafeError,match='Blocked redirect'): await security.fetch_public('http://example.com',10)
    assert urls==['http://example.com','http://private/']
    Response.status=200
    Response.headers={'Content-Type':'text/html'}
    with pytest.raises(SafeError,match='limit'): await security.fetch_public('http://example.com',10)


def test_invalid_media_and_host(setup):
    cfg,p,app,c=setup
    assert c.get('/api/health',headers={'Host':'attacker.invalid'}).status_code==403
    kb=c.post('/api/knowledge-bases',json={'name':'KB'}).json()
    r=c.post('/api/sources/upload',data={'kb_id':kb['id']},files=[('files',('fake.pdf',b'not pdf','application/pdf'))])
    assert r.status_code==400
    cfg.max_bytes=2
    r=c.post('/api/sources/upload',data={'kb_id':kb['id']},files=[('files',('x.md',b'long','text/markdown'))])
    assert r.status_code==400


def zip_container(entries):
    """A minimal ZIP container, so archive uploads are checked against a real structure."""
    import io,zipfile
    buffer=io.BytesIO()
    with zipfile.ZipFile(buffer,'w') as archive:
        for name,content in entries.items(): archive.writestr(name,content)
    return buffer.getvalue()


def epub_bytes():
    return zip_container({
        'mimetype':'application/epub+zip',
        'META-INF/container.xml':'<?xml version="1.0"?><container version="1.0"/>',
        'OEBPS/content.opf':'<?xml version="1.0"?><package version="3.0"/>',
        'OEBPS/ch1.xhtml':'<?xml version="1.0"?><html><body><h1>Atlas</h1>'
                          '<p>The Atlas library opens at 9 AM on weekdays.</p></body></html>'})


def office_bytes():
    """An Office container: the marker document is what separates it from any other ZIP."""
    return zip_container({
        '[Content_Types].xml':'<?xml version="1.0"?><Types/>',
        'docProps/core.xml':'<?xml version="1.0"?><coreProperties/>'})


@pytest.mark.parametrize('name,kind',[('book.epub','epub'),('report.docx','docx'),
                                      ('slides.pptx','pptx'),('sheet.xlsx','xlsx')])
def test_archive_uploads_are_accepted_with_their_own_kind(setup,name,kind):
    """EPUB and Office files are queueable sources, and each keeps its own kind for parsing."""
    cfg,p,app,c=setup
    kb=c.post('/api/knowledge-bases',json={'name':'KB'}).json()
    body=epub_bytes() if kind=='epub' else office_bytes()
    response=c.post('/api/sources/upload',data={'kb_id':kb['id']},
                    files=[('files',(name,body,'application/octet-stream'))])
    assert response.status_code==202,response.text
    source=response.json()['sources'][0]
    assert source['kind']==kind and source['status']=='queued'
    assert c.get(f"/api/sources/{source['id']}/original").content==body
    # The same bytes in another library are a different source, not a dedup hit.
    other=c.post('/api/knowledge-bases',json={'name':'Other'}).json()
    second=c.post('/api/sources/upload',data={'kb_id':other['id']},
                  files=[('files',(name,body,'application/octet-stream'))]).json()['sources'][0]
    assert second['id']!=source['id']


@pytest.mark.parametrize('name,body',[
    ('book.epub',b'not an archive at all'),
    ('book.epub',zip_container({'mimetype':'application/epub+zip'})),          # no container.xml
    ('notes.docx',zip_container({'word/document.xml':'<w:document/>'})),        # no content types
])
def test_renamed_and_malformed_archives_are_refused(setup,name,body):
    cfg,p,app,c=setup
    kb=c.post('/api/knowledge-bases',json={'name':'KB'}).json()
    response=c.post('/api/sources/upload',data={'kb_id':kb['id']},
                    files=[('files',(name,body,'application/octet-stream'))])
    assert response.status_code==400
    assert 'valid EPUB/Office document' in response.json()['detail']
    # The source is reported as failed rather than queued, so nothing reaches the parser.
    items=c.get('/api/sources',params={'kb_id':kb['id']}).json()['items']
    assert [x['status'] for x in items]==['error']
    assert app.state.worker.db.one(
        "SELECT count(*) AS n FROM sources WHERE status='queued' AND deleted=0")['n']==0

async def test_scheduler_serializes_and_prioritizes():
    scheduler=OllamaScheduler(); order=[]
    async def operation(label,chat=False):
        async with scheduler.slot(chat):
            order.append(label)
            await asyncio.sleep(.01)
    async with scheduler.slot():
        ingestion=asyncio.create_task(operation('ingestion'))
        chat=asyncio.create_task(operation('chat',True))
        await asyncio.sleep(.01)
    await asyncio.gather(ingestion,chat)
    assert order==['chat','ingestion']

def test_div_span_pages_are_not_indexed_as_headings_only():
    """Product/SPA pages keep specs in spans; a few stray headings must not hide the content."""
    body = ''.join(f'<span>Spec {i}: value {i}</span>' for i in range(120))
    html = f'<html><head><title>Gadget Specs</title></head><body><a>Overview</a><a>Specs</a>{body}</body></html>'
    blocks = text_sections(html, 'html')
    text = '\n'.join(b['text'] for b in blocks)
    assert len(text) > 1000, text
    assert all(f'Spec {i}: value {i}' in text for i in (0, 60, 119))
    assert 'Overview' in text and 'Gadget Specs' in text

def test_structured_pages_keep_section_provenance():
    html = ('<h1>Display</h1><p>An OLED panel.</p>'
            '<table><tr><th>Size</th><td>6.3 inch</td></tr><tr><th>PPI</th><td>460</td></tr></table>'
            '<h1>Camera</h1><p>A 48 megapixel sensor.</p>')
    blocks = text_sections(html, 'html')
    assert [b['section'] for b in blocks] == ['Display', 'Display', 'Camera']
    assert blocks[1]['text'] == 'Size | 6.3 inch\nPPI | 460'
    assert blocks[2]['text'] == 'A 48 megapixel sensor.'

def test_fallback_still_strips_scripts_and_keeps_tables():
    spam = ''.join(f'<span>Spec {i}</span>' for i in range(200))
    html = f'<body><script>alert(1)</script><table><tr><td>A</td><td>B</td></tr></table>{spam}</body>'
    text = '\n'.join(b['text'] for b in text_sections(html, 'html'))
    assert 'alert(1)' not in text and 'A | B' in text and 'Spec 199' in text

def test_content_free_html_yields_no_blocks():
    assert text_sections('<html><body><script>only()</script></body></html>', 'html') == []
    assert text_sections('<html><body><p>Short note.</p></body></html>', 'html')[0]['text'] == 'Short note.'

def test_no_break_spaces_are_normalised():
    html = '<body>' + '<p>Super\u00a0Retina XDR display</p>' * 30 + '</body>'
    blocks = text_sections(html, 'html')
    assert blocks and all('\u00a0' not in b['text'] for b in blocks)
    assert any('Super Retina XDR display' in b['text'] for b in blocks)

def test_max_evidence_allows_more_than_the_old_twelve_cap(setup):
    """The old le=12 was an artificial limit; larger values must be accepted and persisted."""
    cfg,p,app,c=setup
    from app.config import Config
    make_admin(app,c)
    for value in (1, 12, 13, 24, 40):
        response=c.patch('/api/settings',json={'max_evidence':value})
        assert response.status_code==200, (value, response.text)
        assert response.json()['max_evidence']==value
    assert c.patch('/api/settings',json={'max_evidence':41}).status_code==422
    assert c.patch('/api/settings',json={'max_evidence':0}).status_code==422
    assert c.patch('/api/settings',json={'max_evidence':100}).status_code==422
    assert c.patch('/api/settings',json={'top_k':51}).status_code==422
    assert app.state.db.settings(cfg)['max_evidence']==40

def test_internal_hosts_are_always_accepted(setup, monkeypatch):
    """Healthchecks, local tooling and the tunnel connector use loopback/service names.

    A domain-only ALLOWED_HOSTS previously made the container reject its own healthcheck.
    """
    monkeypatch.setenv('INTERNAL_HOSTS', 'chatbot,local-rag-5757')
    cfg,p,app,c=setup
    for header in ('127.0.0.1:5757', 'localhost:5757', 'chatbot:5757', 'local-rag-5757:5757', 'testserver'):
        assert c.get('/api/health', headers={'Host': header}).status_code == 200, header
    assert c.get('/api/health', headers={'Host': 'attacker.invalid'}).status_code == 403
    assert c.get('/api/health', headers={'Host': 'evil.example.com'}).status_code == 403

def test_unlisted_internal_names_are_rejected(setup):
    cfg,p,app,c=setup
    assert c.get('/api/health', headers={'Host': 'some-other-container:5757'}).status_code == 403

def test_configured_public_hostname_is_restricted_to_the_allowlist(monkeypatch):
    from app.config import Config
    from app.main import create_app
    from fastapi.testclient import TestClient
    import tempfile, pathlib
    monkeypatch.setenv('ALLOWED_HOSTS', 'rag.example.com')
    with tempfile.TemporaryDirectory() as directory:
        cfg = Config(storage=pathlib.Path(directory), frontend=pathlib.Path(directory)/'dist')
        with TestClient(create_app(cfg, FakeProviders(), start_worker=False)) as client:
            assert client.get('/api/health', headers={'Host': 'rag.example.com'}).status_code == 200
            assert client.get('/api/health', headers={'Host': 'other.example.com'}).status_code == 403
            # Internal identities keep working even when only a public domain is listed.
            assert client.get('/api/health', headers={'Host': '127.0.0.1:5757'}).status_code == 200
    monkeypatch.setenv('ALLOWED_HOSTS', '   ')
    with tempfile.TemporaryDirectory() as directory:
        cfg = Config(storage=pathlib.Path(directory), frontend=pathlib.Path(directory)/'dist')
        with TestClient(create_app(cfg, FakeProviders(), start_worker=False)) as client:
            assert client.get('/api/health').status_code == 200
