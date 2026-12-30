"""Real-browser walk through the main screens; saves screenshots to artifacts/.

Run it on the host while the app is up; it signs in through scripts/_session.py:
    uv run --with playwright python scripts/ui_smoke.py [--url ...] [--chromium /path/to/chrome]
Creates and removes only its own synthetic library and conversation. The desktop screenshots show the
signed-in account's conversation titles, so keep them private.
"""
import argparse
import json
import os
import re
import sys
import uuid
from pathlib import Path
from playwright.sync_api import sync_playwright

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _session import browser_cookie  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--url', default='http://127.0.0.1:5757')
    parser.add_argument('--chromium')
    args = parser.parse_args()
    args.url = args.url.rstrip('/')
    output = Path(__file__).resolve().parent.parent / 'artifacts'
    output.mkdir(exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=args.chromium, headless=True, args=['--no-sandbox'])
        context = browser.new_context(viewport={'width': 1440, 'height': 1000}, color_scheme='dark')
        context.add_cookies([browser_cookie(args.url)])
        page = context.new_page()
        errors = []
        page.on('pageerror', lambda e: errors.append(str(e)))
        kb_id = conversation_id = None
        try:
            existing_conversations = {x['id'] for x in context.request.get(args.url + '/api/conversations').json()}
            page.goto(args.url)
            page.get_by_role('heading', name='Make room for better questions.').wait_for()
            page.get_by_role('button', name='Knowledge library', exact=False).click()
            dialog = page.get_by_role('dialog', name='Knowledge library')
            test_name = 'Browser acceptance · Bahasa Melayu · ' + uuid.uuid4().hex[:8]
            dialog.get_by_role('textbox', name='New library name').fill(test_name)
            with page.expect_response(lambda r: r.url.endswith('/api/knowledge-bases') and r.request.method == 'POST') as created_response:
                dialog.get_by_role('button', name='Create', exact=True).click()
            assert created_response.value.ok
            kb_id = created_response.value.json()['id']
            dialog.get_by_label('Active knowledge library').select_option(kb_id)
            dialog.get_by_role('button', name='Close dialog').click()
            page.get_by_label('Add knowledge base to context').select_option(kb_id)
            page.locator('html[data-theme="dark"]').wait_for(state='attached')
            assert page.evaluate("() => getComputedStyle(document.querySelector('.app')).backgroundColor") == 'rgb(0, 0, 0)'
            page.screenshot(path=str(output / 'desktop-dark.png'), full_page=True, animations='disabled')
            page.get_by_role('button', name='Change appearance').click()
            page.locator('html[data-theme="light"]').wait_for(state='attached')
            assert page.evaluate("() => getComputedStyle(document.querySelector('.app')).backgroundColor") == 'rgb(255, 254, 247)'
            page.screenshot(path=str(output / 'desktop-light.png'), full_page=True, animations='disabled')
            page.get_by_role('button', name='Settings & providers').click()
            settings_dialog = page.get_by_role('dialog', name='Workspace settings')
            settings_dialog.get_by_text(re.compile('pgvector', re.I)).first.wait_for()
            kinds = settings_dialog.locator('input').evaluate_all(
                "inputs => inputs.filter(i => !i.closest('.password-form')).map(i => i.type)")
            assert sorted(kinds) == ['checkbox', 'number', 'number'], ('Unexpected input in settings', kinds)
            settings_dialog.get_by_role('button', name='Close dialog').click()
            # An empty library must produce an explicit "not enough evidence" answer, not an invented one.
            question = f'Apakah maklumat dalam dokumen saya? ({uuid.uuid4().hex[:6]})'
            page.get_by_role('textbox', name='Message').fill(question)
            page.get_by_role('button', name='Send message').click()
            page.get_by_role('button', name='Stop generating').wait_for(state='hidden', timeout=120000)
            conversations = context.request.get(args.url + '/api/conversations').json()
            for row in conversations:
                if row['id'] in existing_conversations:
                    continue
                # Only this run's question carries its stamp, so nobody else's new chat can be deleted.
                messages = context.request.get(args.url + '/api/conversations/' + row['id']).json()['messages']
                if messages and messages[0]['content'] == question:
                    conversation_id = row['id']
            assert conversation_id, 'The question was not saved'
            assert page.get_by_role('alert').count() or page.get_by_text('sufficient', exact=False).count() or page.get_by_text('mencukupi', exact=False).count(), 'No explicit missing-evidence/provider state'
            page.set_viewport_size({'width': 390, 'height': 844})
            # Close desktop sidebar if still open after responsive viewport change.
            close_sidebar = page.get_by_role('button', name='Close sidebar', exact=True).first
            if close_sidebar.is_visible(): close_sidebar.click()
            page.screenshot(path=str(output / 'mobile-light.png'), full_page=True, animations='disabled')
            assert page.evaluate('() => document.documentElement.scrollWidth <= window.innerWidth + 1'), 'Mobile horizontal overflow'
            assert not errors, errors
            print(json.dumps({'result': 'PASS', 'console_errors': errors, 'screenshots': [name + '.png' for name in ('desktop-dark', 'desktop-light', 'mobile-light')]}))
        finally:
            if conversation_id: context.request.delete(args.url + '/api/conversations/' + conversation_id)
            if kb_id: context.request.delete(args.url + '/api/knowledge-bases/' + kb_id)
            browser.close()


if __name__ == '__main__':
    main()
