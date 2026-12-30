import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import fitz
import pytest
from PIL import Image

from app import ocr
from app.config import Config, SafeError
from app.db import DB
from app.ingestion import Worker, atomic_json, parse_ocr_progress, reusable_png
from app.ocr import (DOCLING_FORMATS, KIND_SUFFIXES, artifact_label, parse_cache_args,
                     source_kind)
from test_core import add_source
from test_ocr_pages import parse_block


@pytest.fixture
def worker_source(tmp_path):
    cfg = Config(storage=tmp_path)
    db = DB(tmp_path/'rag.db')
    providers = SimpleNamespace(describe=AsyncMock(return_value='mock description'),
                                ocr_page=AsyncMock(return_value='model OCR'),
                                judge_extraction=AsyncMock(return_value=[.9]))
    worker = Worker(db, cfg, providers)
    source = add_source(db, cfg, 'pdf')
    artifacts = worker.path(source)/'artifacts-1'
    artifacts.mkdir()
    yield worker, source, artifacts
    db.conn.close()


@pytest.mark.parametrize('value,expected', [
    ({'phase': 'loading_models', 'total': 48}, ('loading_ocr_models', 10)),
    ({'phase': 'ocr', 'total': 48, 'completed': 24, 'current_page': 25}, ('ocr_page_25_of_48', 22.5)),
    ({'phase': 'ocr', 'total': '99999', 'completed': 99999, 'current_page': 99999}, ('ocr_page_100_of_100', 35)),
    ({'phase': 'ocr', 'total': 48, 'completed': -5, 'current_page': -2}, ('ocr_page_1_of_48', 10)),
    ({'phase': 'ocr', 'total': True, 'completed': float('inf')}, ('loading_ocr_models', 10)),
    ({'phase': 'ocr', 'total': 'secret-provider-token'}, ('loading_ocr_models', 10)),
    ({'phase': 'unknown'}, None),
    ([], None),
])
def test_parse_progress_bounded(value, expected):
    assert parse_ocr_progress(value, 100) == expected


class FakeProcess:
    def __init__(self, events):
        self.events = iter(events)
        self.returncode = None
        self.killed = False

    async def wait(self):
        if self.killed:
            self.returncode = -9
            return -9
        event = next(self.events)
        event(self)
        if self.returncode is None:
            raise asyncio.TimeoutError()
        return self.returncode

    def kill(self):
        self.killed = True


def launch(monkeypatch, process):
    spawn = AsyncMock(return_value=process)
    monkeypatch.setattr(asyncio, 'create_subprocess_exec', spawn)
    return spawn


async def test_subprocess_progress_dedup_nonregression(worker_source, monkeypatch):
    worker, source, artifacts = worker_source
    updates = []
    update = worker.db.update_source
    def record(id, **fields):
        updates.append(fields)
        update(id, **fields)
    monkeypatch.setattr(worker.db, 'update_source', record)
    def signal(completed, page):
        return lambda process: atomic_json(artifacts/'ocr-progress.json', {
            'phase': 'ocr', 'completed': completed, 'total': 48, 'current_page': page})
    def finish(process):
        signal(48, 48)(process)
        atomic_json(artifacts/'ocr-result.json', [{'text': 'private OCR content', 'page': 1}])
        process.returncode = 0
    process = FakeProcess([signal(0, 1), signal(0, 1), signal(24, 25), signal(2, 3), finish])
    spawn = launch(monkeypatch, process)
    result = await worker.run_ocr(source, worker.path(source)/'original', artifacts)
    assert result[0]['page'] == 1
    stages = [u['stage'] for u in updates]
    assert stages[:3] == ['loading_ocr_models', 'ocr_page_1_of_48', 'ocr_page_25_of_48']
    assert stages.count('ocr_page_1_of_48') == 1
    progresses = [u['progress'] for u in updates]
    assert progresses == sorted(progresses)
    assert progresses[-1] == 35
    assert all('private OCR content' not in str(u) for u in updates)
    assert spawn.call_args.kwargs == {'stdout': asyncio.subprocess.DEVNULL, 'stderr': asyncio.subprocess.DEVNULL}


@pytest.mark.parametrize('change', ['cancelled', 'deleted', 'revision'])
async def test_subprocess_cancellation_preserves_checkpoint_and_status(worker_source, monkeypatch, change):
    worker, source, artifacts = worker_source
    checkpoint = artifacts/'ocr-pages'/'page-000001.json'
    checkpoint.parent.mkdir()
    atomic_json(checkpoint, [{'text': 'retained checkpoint'}])
    def cancel(process):
        fields = {'status': 'cancelled', 'stage': 'cancelled'} if change == 'cancelled' else {change: 1 if change == 'deleted' else 2, 'stage': 'new_revision'}
        worker.db.update_source(source['id'], **fields)
        atomic_json(artifacts/'ocr-progress.json', {'phase': 'ocr', 'total': 48, 'completed': 10, 'current_page': 11})
    process = FakeProcess([cancel])
    launch(monkeypatch, process)
    with pytest.raises(SafeError, match='cancelled'):
        await worker.run_ocr(source, worker.path(source)/'original', artifacts)
    assert process.killed
    assert checkpoint.exists()
    row = worker.db.one('SELECT * FROM sources WHERE id=?', (source['id'],))
    assert row['stage'] == ('cancelled' if change == 'cancelled' else 'new_revision')


async def test_subprocess_failure_is_actionable_and_sanitized(worker_source, monkeypatch):
    worker, source, artifacts = worker_source
    def fail(process):
        atomic_json(artifacts/'ocr-progress.json', {'phase': 'unknown', 'error': 'SECRET traceback user text'})
        process.returncode = -9
    launch(monkeypatch, FakeProcess([fail]))
    with pytest.raises(SafeError) as caught:
        await worker.run_ocr(source, worker.path(source)/'original', artifacts)
    message = str(caught.value)
    assert 'memory' in message and 'thread' in message and 'timeout' in message
    assert 'Tesseract' not in message and 'Paddle' not in message
    assert 'SECRET' not in message and 'traceback' not in message


async def test_subprocess_timeout_kills_child(worker_source, monkeypatch):
    worker, source, artifacts = worker_source
    worker.cfg.ocr_timeout = -1
    process = FakeProcess([])
    launch(monkeypatch, process)
    with pytest.raises(SafeError, match='Parsing timed out'):
        await worker.run_ocr(source, worker.path(source)/'original', artifacts)
    assert process.killed


def make_pdf(worker, source, pages=4):
    doc = fitz.open()
    for index in range(pages):
        page = doc.new_page(width=60, height=60)
        # Real ink, so no page is mistaken for a blank page by the routing guard.
        page.insert_text((5, 30), f'Page {index + 1}', fontsize=10)
    doc.save(worker.path(source)/'original')
    doc.close()


def write_checkpoint(artifacts, index, blocks, kind='ocr'):
    """Record a parse the way the parser subprocess does, so cached output can be trusted."""
    path = artifacts/'ocr-pages'/f'page-{index:06d}.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(path, dict(parser=ocr.PARSER, mode='text', kind=kind, blocks=blocks))
    return path


async def test_pdf_reuses_valid_renders_and_cached_ocr(worker_source, monkeypatch):
    worker, source, artifacts = worker_source
    make_pdf(worker, source)
    Image.new('RGB', (45, 45)).save(artifacts/'page-1.png')
    (artifacts/'page-2.png').write_bytes(b'not a png')
    cached_bytes = (artifacts/'page-1.png').read_bytes()
    cached = [parse_block('cached OCR', 'ocr', 1, 'page-1.png')]
    atomic_json(artifacts/'ocr-result.json', cached)
    write_checkpoint(artifacts, 1, cached, kind='ocr')
    worker.run_ocr = AsyncMock(side_effect=AssertionError('cached OCR must not launch subprocess'))
    original_render = fitz.Page.get_pixmap
    rendered = []
    def render(page, *args, **kwargs):
        rendered.append(page.number)
        return original_render(page, *args, **kwargs)
    monkeypatch.setattr(fitz.Page, 'get_pixmap', render)
    monkeypatch.setenv('MAX_VISION_PAGES', '2')
    atomic_json(artifacts/'descriptions.json', [{'text': 'already described', 'page': 1}])
    worker.db.update_source(source['id'], progress=35)
    updates = []
    update = worker.db.update_source
    def record(id, **fields):
        updates.append(fields)
        update(id, **fields)
    monkeypatch.setattr(worker.db, 'update_source', record)
    blocks = await worker.extract(source, worker.path(source))
    assert rendered == [1, 2, 3]
    assert (artifacts/'page-1.png').read_bytes() == cached_bytes
    assert all(reusable_png(artifacts/f'page-{i}.png', 10000) for i in range(1, 5))
    # Page 1 keeps its cached text; pages 2-4 have no text layer and are escalated, then two
    # cached/fresh descriptions are appended.
    assert worker.providers.ocr_page.await_count == 3
    assert [b['page'] for b in blocks] == [1, 2, 3, 4, 1, 2]
    assert blocks[0]['text'] == 'cached OCR'
    assert all(b['parser'] == worker.cfg.ocr_model for b in blocks[1:4])
    escalations = json.loads((artifacts/'escalations.json').read_text())
    assert [e['page'] for e in escalations] == [2, 3, 4]
    worker.providers.describe.assert_awaited_once()
    vision = [u['progress'] for u in updates if u['stage'].startswith('vision')]
    assert vision == [37.5, 40]
    assert all(u['progress'] >= 35 for u in updates)


async def test_render_yields_checks_current_and_closes_pdf(worker_source, monkeypatch):
    worker, source, artifacts = worker_source
    make_pdf(worker, source)
    opened = []
    original_open = fitz.open
    def open_doc(*args, **kwargs):
        doc = original_open(*args, **kwargs)
        opened.append(doc)
        return doc
    monkeypatch.setattr(fitz, 'open', open_doc)
    async def cancel():
        worker.db.update_source(source['id'], status='cancelled', stage='cancelled')
    task = asyncio.create_task(cancel())
    assert await worker.extract(source, worker.path(source)) == []
    await task
    assert opened[0].is_closed
    assert (artifacts/'page-1.png').exists()
    assert not (artifacts/'page-2.png').exists()
    assert worker.db.source(source['id'])['stage'] == 'cancelled'


async def test_cached_ingest_does_not_reset_to_five(worker_source, monkeypatch):
    worker, source, artifacts = worker_source
    # A PDF that already holds a complete parse: an empty result beside its own page checkpoint.
    # The fixture's source is Markdown, so the row is a PDF for this test.
    worker.db.run("UPDATE sources SET kind='pdf' WHERE id=?", (source['id'],))
    source = worker.db.source(source['id'])
    atomic_json(artifacts/'ocr-result.json', [])
    write_checkpoint(artifacts, 1, [], kind='ocr')
    async def extract(*args):
        assert worker.db.source(source['id'])['progress'] == 35
        worker.db.update_source(source['id'], status='cancelled')
        return []
    monkeypatch.setattr(worker, 'extract', extract)
    await worker.ingest(source)


@pytest.mark.parametrize('kind', ['epub', 'docx', 'pptx', 'xlsx'])
async def test_document_kinds_are_staged_under_their_own_extension(
        worker_source, monkeypatch, kind):
    """EPUB and Office sources go to their own backend: no page renders, no vision, no judging.

    The parser selects a format from the input file's name and the stored file is called
    `original`, so the staged name is what decides the backend. Losing that extension sends a
    whole e-book down the single-page image route, which returns no blocks and reports
    'No readable content was extracted.' rather than any error.
    """
    worker, source, artifacts = worker_source
    worker.db.update_source(source['id'], kind=kind)
    source = worker.db.source(source['id'])
    original = worker.path(source)/'original'
    original.write_bytes(b'PK\x03\x04fake container')
    # A paginated document format (PowerPoint, Excel) keeps its real page numbers; a
    # non-paginated one (EPUB, Word) has none, and the cache check must agree either way.
    page = None if parse_cache_args(kind)['whole_document'] else 1
    parsed = [parse_block('The Atlas library opens at 9 AM on weekdays.', kind, page, 'original')]
    calls = []
    async def run_ocr(active, path, output):
        calls.append((path.name, path.parent == worker.path(source), path.suffix))
        # Record the parse exactly where the parser subprocess does, so the cache check has
        # something truthful to validate on the next pass.
        atomic_json(artifacts/'ocr-result.json', parsed)
        write_checkpoint(artifacts, 1, parsed, kind=kind)
        return parsed
    monkeypatch.setattr(worker, 'run_ocr', run_ocr)
    strict = AsyncMock(side_effect=AssertionError('document formats must not reach a model'))
    worker.providers.judge_extraction = strict
    worker.providers.ocr_page = strict
    blocks = await worker.extract(source, worker.path(source))
    # The parser is handed a name it can classify, next to the untouched original.
    suffix = KIND_SUFFIXES[kind]
    assert calls == [(f'ocr-input{suffix}', True, suffix)]
    assert source_kind(suffix) == kind, 'The staged extension must select this kind'
    assert (worker.path(source)/f'ocr-input{suffix}').read_bytes() == b'PK\x03\x04fake container'
    assert original.read_bytes() == b'PK\x03\x04fake container', 'The original is never rewritten'
    assert not (worker.path(source)/'ocr-input.pdf').exists()
    assert not list(artifacts.glob('page-*.png'))
    assert blocks == parsed
    strict.assert_not_awaited()
    worker.providers.describe.assert_not_awaited()
    assert worker.db.source(source['id'])['progress'] == 35
    # A second pass reuses that parse rather than launching the parser again.
    calls.clear()
    assert await worker.extract(source, worker.path(source)) == parsed
    assert calls == []
    # But a parse recorded for another format is never reused: this is what left the real EPUB
    # source failing identically on every retry.
    write_checkpoint(artifacts, 1, parsed, kind='ocr')
    calls.clear()
    assert await worker.extract(source, worker.path(source)) == parsed
    assert calls == [(f'ocr-input{suffix}', True, suffix)]


async def test_an_extensionless_parser_input_is_the_failure_this_guards_against(worker_source):
    """Documents why the staging name exists: no extension is read as an image, not a document."""
    worker, source, artifacts = worker_source
    worker.db.update_source(source['id'], kind='epub')
    source = worker.db.source(source['id'])
    stored = worker.path(source)/'original'
    assert stored.suffix == '', 'Sources are stored without an extension'
    assert source_kind(stored.suffix) == 'ocr'
    assert artifact_label(stored.suffix) == 'image.png'
    assert stored.suffix not in DOCLING_FORMATS


async def test_document_ingest_embeds_its_own_kind(worker_source, monkeypatch):
    """The chunk kind survives to the vector payload, so retrieval can tell formats apart."""
    worker, source, artifacts = worker_source
    worker.db.update_source(source['id'], kind='epub')
    source = worker.db.source(source['id'])
    (worker.path(source)/'original').write_bytes(b'PK\x03\x04fake container')
    parsed = [parse_block('# Atlas\n\nThe Atlas library opens at 9 AM on weekdays.', 'epub',
                          None, 'original')]
    atomic_json(artifacts/'ocr-result.json', parsed)
    write_checkpoint(artifacts, 1, parsed, kind='epub')
    async def embed(texts, chat=False): return [[1.,0.,0.] for _ in texts]
    worker.providers.embed = embed
    worker.providers.upsert = AsyncMock()
    await worker.ingest(source)
    row = worker.db.source(source['id'])
    assert row['status'] == 'ready' and row['chunk_count'] == 1
    payload = worker.providers.upsert.await_args.args[0][0]['payload']
    assert payload['metadata']['kind'] == 'epub' and payload['metadata']['page'] is None
    assert not (artifacts/'escalations.json').exists()


async def test_text_rich_pdf_pages_skip_vision_descriptions(worker_source, monkeypatch):
    """A generated description of a text-rich page duplicates it with invented details.

    Measured on a PDF CV, a vision description contradicted the text layer with a wrong phone
    digit, email domain, university and CGPA. Only pages too thin to retrieve on their own
    may be described; a stale cached description for a now-ineligible page is not reused.
    """
    worker, source, artifacts = worker_source
    make_pdf(worker, source, pages=2)
    rich = [parse_block('Mobile Phone: +60147215934 ' + 'x' * 250, 'ocr', 1, 'page-1.png')]
    thin = [parse_block('tiny', 'ocr', 2, 'page-2.png')]
    atomic_json(artifacts / 'ocr-result.json', rich + thin)
    write_checkpoint(artifacts, 1, rich)
    write_checkpoint(artifacts, 2, thin)
    monkeypatch.setenv('MAX_VISION_PAGES', '2')
    monkeypatch.delenv('VISION_DESCRIPTION_MIN_CHARS', raising=False)
    atomic_json(artifacts / 'descriptions.json', [
        {'text': 'stale description with a wrong phone number', 'page': 1,
         'section': 'Generated visual description', 'kind': 'visual_description',
         'artifact': 'page-1.png'}])
    blocks = await worker.extract(source, worker.path(source))
    worker.providers.describe.assert_awaited_once()
    assert worker.providers.describe.await_args.args[0].name == 'page-2.png'
    descriptions = [b for b in blocks if b.get('kind') == 'visual_description']
    assert [b['page'] for b in descriptions] == [2]
    assert [d['page'] for d in json.loads((artifacts / 'descriptions.json').read_text())] == [2]
