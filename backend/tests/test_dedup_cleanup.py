import hashlib
import sqlite3
import time
import pytest
from app.config import Config,SafeError
from app.db import DB
from app.ingestion import Worker
from test_core import setup,FakeProviders,add_source,own


def upload(client,kb,name='doc.md',data=b'# Title\nSame content'):
    return client.post('/api/sources/upload',data={'kb_id':kb},files=[('files',(name,data,'text/plain'))])


def test_upload_dedup_kind_kb_and_deleted(setup):
    cfg,p,app,c=setup
    kb=c.post('/api/knowledge-bases',json={'name':'One'}).json()['id']
    first=upload(c,kb).json()['sources'][0]
    second=upload(c,kb,'renamed.txt').json()['sources'][0]
    assert first['id']==second['id']
    assert c.get('/api/sources',params={'kb_id':kb}).json()['total']==1
    row=app.state.db.source(first['id'])
    assert row['content_hash']==hashlib.sha256(b'# Title\nSame content').hexdigest()
    tombstone=app.state.db.one("SELECT * FROM sources WHERE stage='duplicate'")
    assert tombstone['deleted']==1 and not (cfg.storage/'sources'/tombstone['id']).exists()
    html=upload(c,kb,'doc.html').json()['sources'][0]
    assert html['id']!=first['id']
    other_kb=c.post('/api/knowledge-bases',json={'name':'Two'}).json()['id']
    assert upload(c,other_kb).json()['sources'][0]['id']!=first['id']
    c.delete('/api/sources/'+first['id'])
    assert c.get('/api/sources/'+first['id']+'/original').status_code==404
    replacement=upload(c,kb).json()['sources'][0]
    assert replacement['id']!=first['id']


def test_upload_dedup_covers_legacy_hashless_source(setup):
    cfg,p,app,c=setup
    row=add_source(app.state.db,cfg,user_id=own(app,c))
    data=(cfg.storage/'sources'/row['id']/'original').read_bytes()
    response=upload(c,row['kb_id'],data=data)
    assert response.status_code==202 and response.json()['sources'][0]['id']==row['id']
    assert app.state.db.source(row['id'])['content_hash']==hashlib.sha256(data).hexdigest()


def test_url_normalized_dedup(setup,monkeypatch):
    import app.main as main
    async def fake_resolve(url): return 'example.com',443,['8.8.8.8']
    monkeypatch.setattr(main,'resolve_public',fake_resolve)
    cfg,p,app,c=setup
    kb=c.post('/api/knowledge-bases',json={'name':'KB'}).json()['id']
    def add(url): return c.post('/api/sources/url',json={'kb_id':kb,'url':url}).json()
    first=add('https://EXAMPLE.com:443')
    assert first['id']==add('https://example.com/')['id']
    assert first['url']=='https://example.com/'
    assert add('https://example.com/?a=1')['id']!=first['id']
    app.state.db.update_source(first['id'],normalized_url=None)
    assert add('https://example.com/')['id']==first['id']


async def test_local_cleanup_before_failed_cloud_then_retry(tmp_path):
    cfg=Config(storage=tmp_path); db=DB(tmp_path/'rag.db'); p=FakeProviders(); worker=Worker(db,cfg,p)
    row=add_source(db,cfg)
    original=worker.path(row)/'original'
    assert original.is_file()
    db.update_source(row['id'],deleted=1,status='cancelled',active_revision=0)
    db.run('INSERT INTO cleanup(source_id) VALUES(?)',(row['id'],))
    async def fail(*args): raise SafeError('Cloud unavailable.')
    p.delete_points=fail
    await worker.cleanup_once()
    assert not worker.path(row).exists()
    assert db.source(row['id']) is None
    pending=db.one('SELECT * FROM cleanup WHERE source_id=?',(row['id'],))
    assert pending['attempts']==1 and pending['next_try']>time.time()
    # Cloud backoff must never block local cleanup for another tombstoned source.
    row2=add_source(db,cfg)
    db.update_source(row2['id'],deleted=1)
    db.run('INSERT INTO cleanup(source_id,next_try) VALUES(?,?)',(row2['id'],time.time()+1000))
    await worker.cleanup_once()
    assert not worker.path(row2).exists()
    async def success(*args): pass
    p.delete_points=success
    db.run('UPDATE cleanup SET next_try=0 WHERE source_id=?',(row['id'],))
    await worker.cleanup_once()
    assert db.one('SELECT * FROM cleanup WHERE source_id=?',(row['id'],)) is None


def test_revision_cleanup_preserves_original_active_and_current(tmp_path):
    cfg=Config(storage=tmp_path); db=DB(tmp_path/'rag.db'); w=Worker(db,cfg,FakeProviders())
    row=add_source(db,cfg); root=w.path(row)
    for revision in (1,2):
        (root/f'artifacts-{revision}').mkdir()
        (root/f'artifacts-{revision}'/'page.png').write_bytes(b'image')
        (root/f'chunks-{revision}.json').write_text('[]')
    db.update_source(row['id'],revision=2,active_revision=1)
    with pytest.raises(SafeError): w.remove_local(row['id'],1)
    with pytest.raises(SafeError): w.remove_local(row['id'],2)
    assert (root/'artifacts-1').exists()
    db.update_source(row['id'],active_revision=2,status='ready')
    w.remove_local(row['id'],1)
    assert not (root/'artifacts-1').exists() and not (root/'chunks-1.json').exists()
    assert (root/'original').exists() and (root/'artifacts-2'/'page.png').exists()
    with pytest.raises(SafeError): w.remove_local(row['id'])


def test_cleanup_refuses_unsafe_and_symlink_targets(tmp_path):
    cfg=Config(storage=tmp_path/'data'); db=DB(cfg.storage/'rag.db'); w=Worker(db,cfg,FakeProviders())
    outside=tmp_path/'outside'; outside.mkdir(); marker=outside/'keep.txt'; marker.write_text('safe')
    with pytest.raises(SafeError): w.remove_local('../outside')
    row=add_source(db,cfg)
    fake_id='00000000-0000-4000-8000-000000000001'
    db.run('INSERT INTO sources(id,kb_id,deleted) VALUES(?,?,1)',(fake_id,row['kb_id']))
    (cfg.storage/'sources'/fake_id).symlink_to(outside,target_is_directory=True)
    with pytest.raises(SafeError): w.remove_local(fake_id)
    assert marker.read_text()=='safe'


def test_hash_migration_preserves_existing_jobs(tmp_path):
    path=tmp_path/'legacy.db'
    conn=sqlite3.connect(path)
    conn.execute('CREATE TABLE sources(id TEXT PRIMARY KEY,kb_id TEXT,name TEXT,kind TEXT,url TEXT,status TEXT,stage TEXT,progress REAL DEFAULT 0,error TEXT,chunk_count INTEGER DEFAULT 0,created_at TEXT,revision INTEGER DEFAULT 1,active_revision INTEGER DEFAULT 0,checkpoint INTEGER DEFAULT 0,attempts INTEGER DEFAULT 0,next_try REAL DEFAULT 0,deleted INTEGER DEFAULT 0)')
    conn.execute("INSERT INTO sources(id,status,checkpoint) VALUES('legacy','queued',8)")
    conn.commit(); conn.close()
    db=DB(path)
    row=db.source('legacy')
    assert row['content_hash'] is None and row['normalized_url'] is None and row['checkpoint']==8
    assert db.one('SELECT * FROM schema_migrations WHERE version=3')
