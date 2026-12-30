"""Ingestion, retrieval and chat acceptance for every kind of input, with D3-Mini reranking off.

Uploads Markdown, HTML, an image and a PDF, imports https://example.com/, then asks one question in
English and one in Bahasa Melayu. Uses real Docling parsing and the real embedding, vision and chat
servers, in a private copy of the app (see _private_app.py).

    docker compose run --rm -T -v "$PWD/scripts:/scripts:ro" chatbot python /scripts/pipeline_smoke.py
"""
import importlib.util
import json
from io import BytesIO

import pymupdf
from PIL import Image, ImageDraw, ImageFont

from _private_app import ask, create_library, private_app, upload, wait_ready

MARKDOWN = (b'# Atlas Library\nThe Atlas library opens at 9 AM on weekdays.\n'
            b'Perpustakaan Atlas ditutup pada hari Ahad.')
HTML = b'<h1>Atlas Library</h1><p>Atlas library opens at 9 AM on weekdays.</p><script>alert(1)</script>'
QUESTIONS = [('What time does Atlas library open on weekdays?', '9'),
             ('Adakah perpustakaan Atlas dibuka pada hari Ahad?', 'Ahad')]


def image_bytes():
    image = Image.new('RGB', (1400, 320), 'white')
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 32)
    draw.text((30, 40), 'Atlas library opens at 9 AM on weekdays.', font=font, fill='black')
    draw.text((30, 130), 'Perpustakaan Atlas ditutup pada hari Ahad.', font=font, fill='black')
    output = BytesIO()
    image.save(output, format='PNG')
    return output.getvalue()


def pdf_bytes():
    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((50, 80), 'Atlas Library', fontsize=22)
    page.insert_text((50, 125), 'The Atlas library opens at 9 AM on weekdays.', fontsize=16)
    try:
        return document.tobytes()
    finally:
        document.close()


def main():
    # Without Docling (a development environment) images and PDFs cannot be parsed, but the
    # Markdown, HTML, URL and chat checks still run.
    docling = importlib.util.find_spec('docling') is not None
    fixtures = [('atlas.md', MARKDOWN, 'text/markdown'), ('atlas.html', HTML, 'text/html')]
    if docling:
        fixtures += [('atlas.png', image_bytes(), 'image/png'), ('atlas.pdf', pdf_bytes(), 'application/pdf')]
    results = []
    with private_app('pipeline') as (client, _app, _cfg):
        kb = create_library(client, 'Pipeline acceptance')
        ids = []
        for filename, content, mime in fixtures:
            source_id = upload(client, kb, filename, content, mime)
            ids.append(source_id)
            source = wait_ready(client, source_id)
            preview = client.get(f'/api/sources/{source_id}/preview').json()
            assert preview['text'] and 'alert(1)' not in preview['text'], preview
            if mime in ('image/png', 'application/pdf'):
                kinds = {block['kind'] for block in preview['blocks']}
                assert {'ocr', 'visual_description'} <= kinds, (filename, kinds)
                original = client.get(f'/api/sources/{source_id}/original')
                assert original.headers['content-type'].startswith(mime)
            results.append({'input': filename, 'chunks': source['chunk_count'],
                            'generated_descriptions': preview['generated_descriptions']})
        assert upload(client, kb, *fixtures[0]) == ids[0], 'The same file was stored twice'

        response = client.post('/api/sources/url', json={'kb_id': kb, 'url': 'https://example.com/'})
        assert response.status_code == 202, response.text
        source = wait_ready(client, response.json()['id'])
        results.append({'input': 'https://example.com/', 'chunks': source['chunk_count']})

        for question, expected in QUESTIONS:
            stream, conversation, answer = ask(client, question, [kb], rerank=False, source_ids=ids)
            assert answer['citations'] and expected.lower() in answer['content'].lower(), answer
            # The first turn names the conversation, after the answer has streamed.
            assert -1 < stream.find('event: title') < stream.index('event: complete'), stream
            title = conversation['title']
            assert title != 'New conversation' and 0 < len(title) <= 60, title
            listed = next(row for row in client.get('/api/conversations').json() if row['id'] == conversation['id'])
            assert listed['title'] == title, listed
            stream, _, _ = ask(client, question, [kb], rerank=False, conversation_id=conversation['id'],
                               source_ids=ids)
            assert 'event: title' not in stream, 'A second turn renamed the conversation'
            results.append({'question': question, 'title': title, 'answer': answer['content'],
                            'citations': len(answer['citations'])})

        assert client.delete('/api/knowledge-bases/' + kb).status_code == 200
        assert client.get(f'/api/sources/{ids[0]}/preview').status_code == 404
    print(json.dumps({'result': 'PASS', 'docling': docling, 'reranking': 'off', 'results': results},
                     ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
