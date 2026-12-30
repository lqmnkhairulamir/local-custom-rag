"""Live browser acceptance: one question answered from two knowledge bases at once.

Creates two small temporary libraries in the running app, selects both in the composer,
verifies the request carries both ids and that the answer cites both, then deletes them.
Synthetic content only; cleanup runs even on failure.

Run it on the host while the app and its models are up; it signs in through scripts/_session.py:
    uv run --with playwright python scripts/multikb_ui_smoke.py [--url ...] [--chromium /path/to/chrome]
"""
import argparse
import json
import os
import sys
import time
import uuid
from playwright.sync_api import sync_playwright

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _session import browser_cookie  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument('--url', default='http://127.0.0.1:5757')
parser.add_argument('--chromium')
args = parser.parse_args()
args.url = args.url.rstrip('/')
stamp = uuid.uuid4().hex[:6]
QUESTION = f'What are the Atlas Reading Room weekday opening and closing times? (check {stamp})'
DOCUMENTS = {
    f'opening-{stamp}.md': ('# Atlas Reading Room\n\nThe Atlas Reading Room opens at '
                            '9:00 AM on weekdays according to the opening roster.'),
    f'closing-{stamp}.md': ('# Atlas Reading Room\n\nThe Atlas Reading Room closes at '
                            '6:00 PM on weekdays according to the closing roster.'),
}


def wait_ready(context, source_id, seconds=300):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        source = context.request.get(f'{args.url}/api/sources/{source_id}').json()
        if source['status'] == 'ready': return source
        if source['status'] == 'error': raise AssertionError(source)
        time.sleep(1)
    raise AssertionError('Ingestion timeout')


def created_here(context, conversation_id):
    """Only this run's question carries its stamp, so nobody else's new chat can be deleted."""
    messages = context.request.get(f'{args.url}/api/conversations/{conversation_id}').json()['messages']
    return bool(messages) and messages[0]['content'] == QUESTION


with sync_playwright() as playwright:
    browser = playwright.chromium.launch(executable_path=args.chromium, headless=True, args=['--no-sandbox'])
    context = browser.new_context(viewport={'width': 1440, 'height': 1000}, color_scheme='light')
    context.add_cookies([browser_cookie(args.url)])
    page = context.new_page()
    errors, chat_payloads = [], []
    page.on('pageerror', lambda error: errors.append(str(error)))
    page.on('request', lambda request: chat_payloads.append(request.post_data)
            if request.url.endswith('/api/chat') else None)
    libraries, before = {}, None
    try:
        before = {row['id'] for row in context.request.get(args.url + '/api/conversations').json()}
        for filename, document in DOCUMENTS.items():
            kb_id = context.request.post(args.url + '/api/knowledge-bases',
                data=json.dumps({'name': f'Multi-library {filename}'}),
                headers={'Content-Type': 'application/json'}).json()['id']
            libraries[filename] = kb_id  # recorded at once, so a failed upload is still cleaned up
            upload = context.request.post(args.url + '/api/sources/upload', multipart={
                'kb_id': kb_id,
                'files': {'name': filename, 'mimeType': 'text/markdown', 'buffer': document.encode()}})
            assert upload.ok, upload.text()
            wait_ready(context, upload.json()['sources'][0]['id'])

        page.goto(args.url)
        picker = page.get_by_label('Add knowledge base to context')
        picker.wait_for()
        for filename, kb_id in libraries.items():
            picker.select_option(kb_id)
        selected_chips = page.locator('.context-bar button')
        assert selected_chips.count() == 2, 'Both libraries should appear as context chips'

        page.get_by_role('textbox', name='Message').fill(QUESTION)
        page.get_by_role('button', name='Send message').click()
        page.get_by_role('button', name='Stop generating').wait_for(state='hidden', timeout=240000)

        assert chat_payloads, 'No chat request was sent'
        payload = json.loads(chat_payloads[-1])
        assert set(payload['kb_ids']) == set(libraries.values()), ('Request did not carry both libraries', payload['kb_ids'])

        conversations = context.request.get(args.url + '/api/conversations').json()
        created = [row for row in conversations if row['id'] not in before and created_here(context, row['id'])]
        assert len(created) == 1, 'Expected exactly one new conversation'
        detail = context.request.get(f"{args.url}/api/conversations/{created[0]['id']}").json()
        answer = [m for m in detail['messages'] if m['role'] == 'assistant'][-1]
        cited = sorted({c['name'] for c in answer['citations']})
        assert cited == sorted(DOCUMENTS), ('Answer did not cite both libraries', cited)
        assert '9' in answer['content'] and '6' in answer['content'], answer['content']
        for filename in DOCUMENTS:
            page.locator('.source-chips', has_text=filename).first.wait_for(timeout=15000)
        assert not errors, errors
        print(json.dumps({'result': 'PASS', 'request_kb_ids': len(payload['kb_ids']),
                          'libraries_cited': cited, 'answer': answer['content'],
                          'ui_source_chips_show_both': True, 'console_errors': errors}, ensure_ascii=False))
    finally:
        # `before` is unset when the first request failed; nothing was created then.
        if before is not None:
            for row in context.request.get(args.url + '/api/conversations').json():
                if row['id'] not in before and created_here(context, row['id']):
                    context.request.delete(f"{args.url}/api/conversations/{row['id']}")
        for kb_id in libraries.values():
            context.request.delete(args.url + '/api/knowledge-bases/' + kb_id)
        browser.close()
