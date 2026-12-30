"""Web page acceptance: fetch real product pages, then answer from one of them.

Uses the app's own protected fetcher and the real embedding and chat servers, with D3-Mini reranking
off, in a private copy of the app (see _private_app.py). It needs internet access, and it can fail
when a site changes its page or blocks the request, so read a failure before blaming the app.

    docker compose run --rm -T -v "$PWD/scripts:/scripts:ro" chatbot python /scripts/url_extraction_smoke.py
"""
import asyncio
import json

from _private_app import ask, create_library, private_app, wait_ready
from app.ingestion import text_sections
from app.security import fetch_public

APPLE = 'https://www.apple.com/my/iphone-17/specs/'
XIAOMI = 'https://www.mi.com/global/product/xiaomi-17/specs/'
# Tokens that only appear in the real specification body, not in navigation or headings.
EXPECTED = {APPLE: ('Super Retina XDR', 'ProMotion'), XIAOMI: ('Snapdragon', 'CrystalRes', 'LPDDR5X')}


async def extract(url):
    data, _mime, _final = await fetch_public(url, 100 * 1024 * 1024)
    text = '\n'.join(block['text'] for block in text_sections(data.decode('utf-8', 'replace'), 'html'))
    flattened = ' '.join(text.replace('\u00a0', ' ').split())
    missing = [token for token in EXPECTED[url] if token not in flattened]
    assert not missing, (url, 'Expected specification text was not extracted', missing)
    return len(text)


def main():
    extracted = {url: asyncio.run(extract(url)) for url in EXPECTED}
    with private_app('url_smoke') as (client, _app, _cfg):
        kb = create_library(client, 'Fetched pages')
        created = client.post('/api/sources/url', json={'kb_id': kb, 'url': XIAOMI})
        assert created.status_code == 202, created.text
        source = wait_ready(client, created.json()['id'])
        _, _, answer = ask(client, 'What processor, memory and display does the Xiaomi 17 have?', [kb], rerank=False)
        assert 'snapdragon' in answer['content'].lower(), answer['content']
        assert answer['citations'], 'The answer should cite the fetched page'
    print(json.dumps({'result': 'PASS', 'extracted_chars': extracted, 'chunks': source['chunk_count'],
                      'answer': answer['content'][:220], 'citations': len(answer['citations'])},
                     ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
