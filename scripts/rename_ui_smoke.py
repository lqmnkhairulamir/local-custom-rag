"""Real-browser acceptance for conversation renaming; creates and removes only its own data.

Run it on the host while the app is up; it signs in through scripts/_session.py:
    uv run --with playwright python scripts/rename_ui_smoke.py [--url ...] [--chromium /path/to/chrome]
"""
import argparse
import json
import os
import sys
import uuid
from playwright.sync_api import sync_playwright

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _session import browser_cookie  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument('--url', default='http://127.0.0.1:5757')
parser.add_argument('--chromium')
args = parser.parse_args()
args.url = args.url.rstrip('/')
original = 'Rename check ' + uuid.uuid4().hex[:8]
renamed = 'Renamed conversation ' + uuid.uuid4().hex[:6]

with sync_playwright() as playwright:
    browser = playwright.chromium.launch(executable_path=args.chromium, headless=True, args=['--no-sandbox'])
    try:
        context = browser.new_context(viewport={'width': 1440, 'height': 1000}, color_scheme='light')
        context.add_cookies([browser_cookie(args.url)])
        page = context.new_page()
        errors = []
        page.on('pageerror', lambda error: errors.append(str(error)))
        created = context.request.post(args.url + '/api/conversations', data=json.dumps({'title': original}),
                                       headers={'Content-Type': 'application/json'}).json()
        conversation_id = created['id']
        try:
            page.goto(args.url)
            page.get_by_role('button', name=f'Rename {original}').wait_for()
            page.get_by_role('button', name=f'Rename {original}').click()
            field = page.get_by_role('textbox', name=f'Rename {original}')
            field.fill(renamed)
            field.press('Enter')
            page.get_by_role('button', name=f'Rename {renamed}').wait_for(timeout=15000)
            listed = context.request.get(args.url + '/api/conversations').json()
            stored = next(row for row in listed if row['id'] == conversation_id)['title']
            assert stored == renamed, ('Server did not persist the rename', stored)
            # Reload proves the new title comes from saved state rather than optimistic UI only.
            page.reload()
            page.get_by_role('button', name=f'Rename {renamed}').wait_for(timeout=15000)
            page.get_by_role('button', name=f'Rename {renamed}').click()
            page.get_by_role('textbox', name=f'Rename {renamed}').fill('discarded on escape')
            page.get_by_role('textbox', name=f'Rename {renamed}').press('Escape')
            page.get_by_role('button', name=f'Rename {renamed}').wait_for(timeout=15000)
            after_escape = context.request.get(args.url + '/api/conversations').json()
            assert next(row for row in after_escape if row['id'] == conversation_id)['title'] == renamed, 'Escape saved a title'
            assert not errors, errors
            print(json.dumps({'result': 'PASS', 'renamed_via_sidebar': True, 'persisted_on_server': True,
                              'survives_reload': True, 'escape_cancels': True,
                              'console_errors': errors, 'model_calls': 'none'}))
        finally:
            context.request.delete(args.url + '/api/conversations/' + conversation_id)
            browser.close()
    finally:
        pass
