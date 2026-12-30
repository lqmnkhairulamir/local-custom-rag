"""Read-only page-routing probe: what each page of a PDF contains and where it would be sent.

For every page of one ingested source (or one PDF path) this prints the size of the text layer and
the route the page would take. It writes nothing to your data. --d3 adds D3-Mini's usability score
for a bounded sample of each page, and --ocr transcribes the pages routed to the OCR model. The
output can contain text from your documents.

    docker compose exec -T chatbot python - [source-id-or-pdf-path] < scripts/ocr_route_probe.py
    docker compose exec -T chatbot python - <source> --d3 --ocr < scripts/ocr_route_probe.py

Without a source it uses the oldest PDF. To calibrate DECISION_OCR_MIN, compare the scores of pages
you know are readable with those of pages this probe shows as garbled. The app itself applies the
scores only when DECISION_OCR_ENABLED=true.
"""
import argparse
import asyncio
import json
import sqlite3
import tempfile
from pathlib import Path

import pymupdf

from app.config import Config
from app.ingestion import page_ink_percent
from app.providers import Providers


def resolve_target(storage, target):
    """Accept a PDF path, a source id prefix, or fall back to the oldest PDF source."""
    if target and Path(target).is_file():
        return Path(target), None
    database = (storage / 'rag.sqlite3').resolve()
    connection = sqlite3.connect(f'file:{database}?mode=ro', uri=True)
    connection.row_factory = sqlite3.Row
    try:
        rows = [dict(row) for row in connection.execute(
            "SELECT * FROM sources WHERE deleted=0 AND kind='pdf' ORDER BY created_at")]
    finally:
        connection.close()
    rows = [row for row in rows if row['id'].startswith(target)] if target else rows
    if not rows:
        raise SystemExit('No matching PDF source. Pass a source id or a PDF path.')
    return storage / 'sources' / rows[0]['id'] / 'original', rows[0]


def stored_escalations(artifacts):
    try:
        return {item['page']: item for item in json.loads((artifacts / 'escalations.json').read_text())}
    except (OSError, ValueError, TypeError, KeyError):
        return {}


async def probe(cfg, args, scratch):
    providers = Providers(cfg)
    pdf, row = resolve_target(cfg.storage, args.target)
    artifacts = pdf.parent / f"artifacts-{row['active_revision'] or row['revision']}" if row else None
    escalations = stored_escalations(artifacts) if artifacts else {}
    texts, images = {}, {}
    with pymupdf.open(pdf, filetype='pdf') as document:
        for number, page in enumerate(document, 1):
            texts[number] = page.get_text().strip()
            stored = artifacts / f'page-{number}.png' if artifacts else None
            if stored and stored.is_file():
                images[number] = stored
            elif not texts[number]:
                # Only pages without text need an image, for the blank check and for --ocr.
                images[number] = scratch / f'page-{number}.png'
                page.get_pixmap(dpi=150).save(images[number])
    print('SOURCE', json.dumps(row['name'] if row else str(pdf), ensure_ascii=False), 'PAGES', len(texts))

    scores = {}
    if args.d3:
        if not cfg.llama_decision_url:
            raise SystemExit('--d3 needs LLAMA_DECISION_URL.')
        judged = [page for page in sorted(texts) if texts[page]]
        for start in range(0, len(judged), cfg.jev_ocr_batch_pages):
            batch = judged[start:start + cfg.jev_ocr_batch_pages]
            values = await providers.judge_extraction([texts[page][:cfg.jev_ocr_sample_chars] for page in batch])
            scores.update(zip(batch, values))

    rows = []
    for page, text in sorted(texts.items()):
        coverage = page_ink_percent(images[page]) if page in images else None
        # Matches Worker.route_pages: no text and no ink is dropped, never described.
        if not text:
            route = 'dropped_blank' if coverage is not None and coverage < cfg.ocr_blank_page_percent else 'ocr_model'
        else:
            route = 'ocr_model' if scores.get(page, 1) < cfg.jev_ocr_min else 'text_layer'
        entry = {'page': page, 'text_layer_chars': len(text), 'route': route}
        if coverage is not None:
            entry['ink_percent'] = round(coverage, 2)
        if page in scores:
            entry['d3_score'] = round(scores[page], 4)
        if page in escalations:
            entry['stored_ocr_chars'] = len(escalations[page]['text'])
        if args.ocr and route == 'ocr_model' and page in images:
            try:
                parsed = (await providers.ocr_page(images[page])).strip()
                entry.update(ocr_chars=len(parsed), ocr_sample=parsed[:120])
            except Exception as error:
                entry['ocr_error'] = str(error)[:120]
        rows.append(entry)
        print('PAGE', json.dumps(entry, ensure_ascii=False))
    routes = [entry['route'] for entry in rows]
    print('SUMMARY', json.dumps({
        **{route: routes.count(route) for route in ('text_layer', 'ocr_model', 'dropped_blank')},
        'decision_ocr_enabled': cfg.jev_ocr_enabled, 'decision_ocr_min': cfg.jev_ocr_min,
        'sample_chars': cfg.jev_ocr_sample_chars, 'blank_page_percent': cfg.ocr_blank_page_percent,
        'ocr_model_name': cfg.ocr_model, 'stored_transcriptions': len(escalations)}, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('target', nargs='?', default='', help='source id (or its first characters) or a PDF path')
    # The old names keep working.
    parser.add_argument('--d3', '--jev', action='store_true', help='score page text with D3-Mini')
    parser.add_argument('--ocr', '--ollama', action='store_true', help='transcribe pages routed to the OCR model')
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix='ocr-route-') as scratch:
        asyncio.run(probe(Config(), args, Path(scratch)))


if __name__ == '__main__':
    main()
