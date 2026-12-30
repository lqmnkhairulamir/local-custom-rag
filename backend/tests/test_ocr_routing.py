"""Page-routing contract: which pages reach the local OCR model and why.

These tests call the routing decision directly. End-to-end ordering through extract() is
covered by test_ocr_progress.
"""
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.config import Config, SafeError
from app.db import DB
from app.ingestion import Worker, atomic_json, page_ink_percent
from app.providers import OCR_PROMPT
from test_core import add_source


def build(tmp_path, **env):
    cfg = Config(storage=tmp_path)
    for key, value in env.items():
        setattr(cfg, key, value)
    db = DB(tmp_path/'rag.db')
    providers = SimpleNamespace(describe=AsyncMock(return_value='description'),
                                ocr_page=AsyncMock(return_value='model text'),
                                judge_extraction=AsyncMock(return_value=[.9]))
    worker = Worker(db, cfg, providers)
    source = add_source(db, cfg, 'pdf')
    artifacts = worker.path(source)/'artifacts-1'
    artifacts.mkdir()
    return worker, source, artifacts, providers, db


def page_images(artifacts, pages, text='something'):
    """Rendered pages with visible ink, so nothing is mistaken for a blank page."""
    from PIL import Image, ImageDraw
    images = []
    for page in pages:
        path = artifacts/f'page-{page}.png'
        image = Image.new('L', (60, 60), 255)
        if text is not None:
            ImageDraw.Draw(image).rectangle((5, 5, 55, 40), fill=0)
        image.save(path)
        images.append((page, path))
    return images


def blank_images(artifacts, pages):
    from PIL import Image
    images = []
    for page in pages:
        path = artifacts/f'page-{page}.png'
        Image.new('L', (60, 60), 255).save(path)
        images.append((page, path))
    return images


def block(page, text, section=None):
    return {'text': text, 'page': page, 'section': section, 'kind': 'ocr', 'bbox': None,
            'block_type': 'text', 'artifact': f'page-{page}.png'}


def texts_by_page(blocks):
    grouped = {}
    for value in blocks:
        grouped.setdefault(value['page'], []).append(value['text'])
    return grouped


async def test_pages_without_text_escalate_without_being_judged(tmp_path):
    worker, source, artifacts, providers, db = build(tmp_path, jev_ocr_enabled=True)
    images = page_images(artifacts, (1, 2))
    blocks = [block(1, 'Readable page text')]
    result = await worker.route_pages(source, blocks, images, artifacts)
    # Only page 1 had text to judge; page 2 escalates unconditionally because it produced none.
    assert [call.args[0] for call in providers.judge_extraction.await_args_list] == [['Readable page text']]
    assert providers.ocr_page.await_count == 1
    assert texts_by_page(result) == {1: ['Readable page text'], 2: ['model text']}
    assert result[1] == {'text': 'model text', 'page': 2, 'section': None, 'kind': 'ocr',
                         'bbox': None, 'block_type': 'ocr_model', 'artifact': 'page-2.png',
                         'parser': 'gemma-4-12b-it-qat'}
    db.conn.close()


async def test_route_rule_applies_even_when_jev_routing_is_disabled(tmp_path):
    worker, source, artifacts, providers, db = build(tmp_path, jev_ocr_enabled=False)
    images = page_images(artifacts, (1, 2))
    result = await worker.route_pages(source, [block(1, 'Page one')], images, artifacts)
    providers.judge_extraction.assert_not_awaited()
    assert providers.ocr_page.await_count == 1
    assert texts_by_page(result) == {1: ['Page one'], 2: ['model text']}
    db.conn.close()


@pytest.mark.parametrize('score,escalated', [(.5, False), (.9, False), (.49, True), (0.0, True)])
async def test_jev_judgment_escalates_only_below_the_floor(tmp_path, score, escalated):
    worker, source, artifacts, providers, db = build(tmp_path, jev_ocr_enabled=True, jev_ocr_min=.5)
    providers.judge_extraction = AsyncMock(return_value=[score])
    images = page_images(artifacts, (7,))
    result = await worker.route_pages(source, [block(7, 'Some page text')], images, artifacts)
    assert texts_by_page(result) == {7: ['model text'] if escalated else ['Some page text']}
    assert providers.ocr_page.await_count == (1 if escalated else 0)
    db.conn.close()


async def test_jev_receives_a_truncated_sample_and_batched_pages(tmp_path):
    worker, source, artifacts, providers, db = build(
        tmp_path, jev_ocr_enabled=True, jev_ocr_sample_chars=10, jev_ocr_batch_pages=2)
    calls = []

    async def judge(samples):
        calls.append(list(samples))
        return [.9] * len(samples)

    providers.judge_extraction = judge
    images = page_images(artifacts, (1, 2, 3))
    blocks = [block(1, 'x' * 50), block(2, 'second page body'), block(3, 'third page body')]
    result = await worker.route_pages(source, blocks, images, artifacts)
    assert calls == [['xxxxxxxxxx', 'second pag'], ['third page']]
    providers.ocr_page.assert_not_awaited()
    assert texts_by_page(result)[1] == ['x' * 50]
    db.conn.close()


async def test_escalation_is_capped_and_the_rest_keep_first_pass_text(tmp_path):
    worker, source, artifacts, providers, db = build(
        tmp_path, jev_ocr_enabled=True, jev_ocr_min=.9, jev_ocr_max_pages=2)
    providers.judge_extraction = AsyncMock(return_value=[.1, .1, .1])
    images = page_images(artifacts, (1, 2, 3))
    blocks = [block(1, 'first'), block(2, 'second'), block(3, 'third')]
    result = await worker.route_pages(source, blocks, images, artifacts)
    assert providers.ocr_page.await_count == 2
    assert texts_by_page(result) == {1: ['model text'], 2: ['model text'], 3: ['third']}
    db.conn.close()


async def test_blank_pages_are_never_sent_to_the_ocr_model(tmp_path):
    # A blank page invites invented commentary ("this appears to be a blank white canvas"),
    # which would be indexed as document text. Measured on a real scan: such pages are 0% ink.
    worker, source, artifacts, providers, db = build(tmp_path, jev_ocr_enabled=True)
    images = blank_images(artifacts, (2, 3)) + page_images(artifacts, (4,))
    blocks = [block(4, 'page four text')]
    result = await worker.route_pages(source, blocks, images, artifacts)
    providers.ocr_page.assert_not_awaited()
    # Only the page that actually had text is judged; the blank pages are dropped silently.
    assert [call.args[0] for call in providers.judge_extraction.await_args_list] == [['page four text']]
    assert texts_by_page(result) == {4: ['page four text']}
    db.conn.close()


async def test_a_page_with_ink_but_no_text_layer_is_still_escalated(tmp_path):
    worker, source, artifacts, providers, db = build(tmp_path, jev_ocr_enabled=True)
    images = page_images(artifacts, (1,))
    result = await worker.route_pages(source, [], images, artifacts)
    assert providers.ocr_page.await_count == 1
    assert texts_by_page(result) == {1: ['model text']}
    db.conn.close()


async def test_blank_page_threshold_is_configurable(tmp_path):
    worker, source, artifacts, providers, db = build(tmp_path, jev_ocr_enabled=False)
    images = page_images(artifacts, (1,))
    # The synthetic ink block covers 51*36 of 3600 pixels, far above the default floor.
    assert 0 < page_ink_percent(artifacts/'page-1.png') < 100
    worker.cfg.ocr_blank_page_percent = 99.0
    result = await worker.route_pages(source, [], images, artifacts)
    providers.ocr_page.assert_not_awaited()
    assert result == []
    db.conn.close()


def test_page_ink_percent_reports_unreadable_images_as_none(tmp_path):
    path = tmp_path/'page-1.png'
    path.write_bytes(b'not an image')
    assert page_ink_percent(path) is None


async def test_cached_escalation_is_reused_and_keyed_by_model_and_prompt(tmp_path):
    worker, source, artifacts, providers, db = build(tmp_path, jev_ocr_enabled=False)
    images = page_images(artifacts, (2,))
    first = await worker.route_pages(source, [], images, artifacts)
    assert texts_by_page(first) == {2: ['model text']}
    assert providers.ocr_page.await_count == 1
    # A retried ingestion must not pay for the same page twice.
    second = await worker.route_pages(source, [], images, artifacts)
    assert texts_by_page(second) == {2: ['model text']}
    assert providers.ocr_page.await_count == 1
    # A different model or prompt invalidates the cache.
    worker.cfg.ocr_model = 'another-ocr'
    providers.ocr_page = AsyncMock(return_value='other text')
    third = await worker.route_pages(source, [], images, artifacts)
    assert third[0]['parser'] == 'another-ocr'
    assert providers.ocr_page.await_count == 1
    db.conn.close()


async def test_ollama_failure_keeps_first_pass_text_and_does_not_fail_ingestion(tmp_path):
    worker, source, artifacts, providers, db = build(tmp_path, jev_ocr_enabled=True, jev_ocr_min=.9)
    providers.judge_extraction = AsyncMock(return_value=[.1])
    providers.ocr_page = AsyncMock(side_effect=SafeError('The local OCR model is unreachable.'))
    images = page_images(artifacts, (1,))
    result = await worker.route_pages(source, [block(1, 'usable text')], images, artifacts)
    assert texts_by_page(result) == {1: ['usable text']}
    assert not (artifacts/'escalations.json').exists()
    db.conn.close()


async def test_empty_model_output_is_rejected_rather_than_replacing_text(tmp_path):
    worker, source, artifacts, providers, db = build(tmp_path, jev_ocr_enabled=False)
    providers.ocr_page = AsyncMock(return_value='   \n ')
    images = page_images(artifacts, (1,))
    result = await worker.route_pages(source, [block(1, 'usable text')], images, artifacts)
    assert texts_by_page(result) == {1: ['usable text']}
    assert not (artifacts/'escalations.json').exists()
    db.conn.close()


async def test_jev_routing_failure_propagates_and_is_never_silently_ignored(tmp_path):
    worker, source, artifacts, providers, db = build(tmp_path, jev_ocr_enabled=True)
    providers.judge_extraction = AsyncMock(side_effect=SafeError('Jev page routing failed.'))
    images = page_images(artifacts, (1,))
    with pytest.raises(SafeError, match='page routing failed'):
        await worker.route_pages(source, [block(1, 'text')], images, artifacts)
    providers.ocr_page.assert_not_awaited()
    db.conn.close()


async def test_non_escalated_pages_keep_their_block_structure_and_order(tmp_path):
    worker, source, artifacts, providers, db = build(tmp_path, jev_ocr_enabled=False)
    images = page_images(artifacts, (1, 2))
    # Page 1 has two blocks with a section; page 2 produced none and escalates.
    blocks = [block(1, 'heading', section='S'), block(1, 'body', section='S')]
    result = await worker.route_pages(source, blocks, images, artifacts)
    assert [value['text'] for value in result] == ['heading', 'body', 'model text']
    assert result[0]['section'] == 'S' and result[1]['section'] == 'S'
    assert result[2] == {'text': 'model text', 'page': 2, 'section': None, 'kind': 'ocr',
                         'bbox': None, 'block_type': 'ocr_model', 'artifact': 'page-2.png',
                         'parser': 'gemma-4-12b-it-qat'}
    db.conn.close()


async def test_missing_page_image_is_skipped_rather_than_invented(tmp_path):
    worker, source, artifacts, providers, db = build(tmp_path, jev_ocr_enabled=False)
    images = [(3, artifacts/'page-3.png')]  # declared but never rendered
    result = await worker.route_pages(source, [], images, artifacts)
    providers.ocr_page.assert_not_awaited()
    assert result == []
    db.conn.close()


async def test_corrupt_escalation_cache_is_ignored_not_trusted(tmp_path):
    worker, source, artifacts, providers, db = build(tmp_path, jev_ocr_enabled=False)
    atomic_json(artifacts/'escalations.json', [{'page': 'not-an-int', 'text': 5, 'model': 'x'}])
    images = page_images(artifacts, (1,))
    result = await worker.route_pages(source, [], images, artifacts)
    assert texts_by_page(result) == {1: ['model text']}
    entry = json.loads((artifacts/'escalations.json').read_text())[0]
    assert entry['prompt'] == OCR_PROMPT
    db.conn.close()
