"""Read-only browser check of the settings panel, the privacy notice, both themes and mobile width.

Run it on the host while the app is up; it signs in through scripts/_session.py:
    uv run --with playwright python scripts/jev_ui_smoke.py [--url ...] [--chromium /path/to/chrome]
It sends no question and saves no settings.
"""
import argparse
import json
import os
import sys
from playwright.sync_api import sync_playwright

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _session import browser_cookie  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument('--url', default='http://127.0.0.1:5757')
parser.add_argument('--chromium')
args = parser.parse_args()
args.url = args.url.rstrip('/')

with sync_playwright() as playwright:
    browser = playwright.chromium.launch(
        executable_path=args.chromium,
        headless=True, args=['--no-sandbox'])
    try:
        context = browser.new_context(viewport={'width': 1440, 'height': 1000}, color_scheme='dark')
        context.add_cookies([browser_cookie(args.url)])
        page = context.new_page()
        errors = []
        page.on('pageerror', lambda error: errors.append(str(error)))
        page.goto(args.url)
        page.get_by_role('heading', name='Make room for better questions.').wait_for()
        page.add_style_tag(content='* { transition: none !important; animation: none !important; }')
        page.locator('html[data-theme="dark"]').wait_for(state='attached')
        assert page.evaluate("() => getComputedStyle(document.querySelector('.app')).backgroundColor") == 'rgb(0, 0, 0)'
        page.get_by_role('button', name='Change appearance').click()
        page.locator('html[data-theme="light"]').wait_for(state='attached')
        assert page.evaluate("() => getComputedStyle(document.querySelector('.app')).backgroundColor") == 'rgb(255, 254, 247)'
        page.get_by_role('button', name='Settings & providers').click()
        dialog = page.get_by_role('dialog', name='Workspace settings')
        dialog.get_by_text('D3-Mini · relevance reranking', exact=True).wait_for()
        dialog.get_by_text('Use D3-Mini relevance reranking', exact=True).wait_for()
        dialog.get_by_text('D3-Mini receives the query with recent question context and retrieved passage text for relevance filtering.', exact=True).wait_for()
        for label in ('llama.cpp', 'PGVector', 'OCR'):
            dialog.locator('.provider strong', has_text=label).wait_for()
        # Outside the change-password form there must be no field that could ask for a key or URL.
        kinds = dialog.locator('input').evaluate_all(
            "inputs => inputs.filter(i => !i.closest('.password-form')).map(i => i.type)")
        assert sorted(kinds) == ['checkbox', 'number', 'number'], kinds
        privacy = dialog.locator('.privacy').inner_text()
        assert 'Everything runs locally' in privacy and 'no draft answer is sent' in privacy, privacy
        page.set_viewport_size({'width': 390, 'height': 844})
        assert page.evaluate('() => document.documentElement.scrollWidth <= window.innerWidth + 1')
        assert not errors, errors
        print(json.dumps({'result': 'PASS', 'provider_labels': True, 'privacy_notice': True,
                          'theme_colors_preserved': True, 'mobile_no_overflow': True,
                          'console_errors': errors, 'chat_or_settings_mutations': False}))
    finally:
        browser.close()
