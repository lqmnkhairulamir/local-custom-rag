"""Live parser smoke: PDF text-layer extraction, the no-text-layer route signal, and EPUB.

No API keys or cloud services. First use downloads Docling layout model weights to cache.
A PDF is read from its own text layer; an image or a scanned PDF has none, so nothing is
parsed locally and the worker routes those pages to the local OCR model instead.
An EPUB is read whole in reading order by Docling's own EPUB backend, which loads no layout
or OCR models: its blocks carry a chapter section and no page number, and no page image is
rendered for it.
Run in the built application container; temporary test documents are local only.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile
import fitz
from PIL import Image, ImageDraw, ImageFont

EPUB_CONTAINER = '<?xml version="1.0"?><container version="1.0" ' \
                 'xmlns="urn:oasis:names:tc:opendocument:xmlns:container"><rootfiles>' \
                 '<rootfile full-path="OEBPS/content.opf" ' \
                 'media-type="application/oebps-package+xml"/></rootfiles></container>'
EPUB_PACKAGE = '<?xml version="1.0"?><package xmlns="http://www.idpf.org/2007/opf" ' \
               'version="3.0" unique-identifier="id"><metadata ' \
               'xmlns:dc="http://purl.org/dc/elements/1.1/"><dc:title>Atlas Handbook</dc:title>' \
               '</metadata><manifest><item id="c1" href="ch1.xhtml" ' \
               'media-type="application/xhtml+xml"/><item id="c2" href="ch2.xhtml" ' \
               'media-type="application/xhtml+xml"/></manifest><spine>' \
               '<itemref idref="c1"/><itemref idref="c2"/></spine></package>'


def write_epub(path):
    """A two-chapter book: chapter one carries the claim the parser must preserve."""
    with zipfile.ZipFile(path, 'w') as book:
        book.writestr('mimetype', 'application/epub+zip')
        book.writestr('META-INF/container.xml', EPUB_CONTAINER)
        book.writestr('OEBPS/content.opf', EPUB_PACKAGE)
        book.writestr('OEBPS/ch1.xhtml', '<?xml version="1.0"?>'
                      '<html xmlns="http://www.w3.org/1999/xhtml"><body>'
                      '<h1>Opening hours</h1>'
                      '<p>The Atlas library opens at 9 AM on weekdays.</p></body></html>')
        book.writestr('OEBPS/ch2.xhtml', '<?xml version="1.0"?>'
                      '<html xmlns="http://www.w3.org/1999/xhtml"><body>'
                      '<h1>Closing day</h1>'
                      '<p>Perpustakaan Atlas ditutup pada hari Ahad.</p></body></html>')
    return path


def parse(root, filename):
    """Run the parser subprocess on one file and return its blocks plus progress."""
    output = root / (filename + '-output')
    output.mkdir()
    subprocess.run([sys.executable, '-m', 'app.ocr', str(root / filename), str(output)],
                   check=True, timeout=1200)
    blocks = json.loads((output / 'ocr-result.json').read_text())
    progress = json.loads((output / 'ocr-progress.json').read_text())
    assert progress['completed'] == progress['total'], progress
    return output, blocks


def main():
    storage = Path(os.getenv('STORAGE_DIR', '/app/data')).resolve()
    with tempfile.TemporaryDirectory(prefix='ocr-smoke-', dir=storage) as directory:
        root = Path(directory).resolve()
        assert root.parent == storage and root.name.startswith('ocr-smoke-')
        font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 34)
        image = Image.new('RGB', (1400, 360), 'white')
        draw = ImageDraw.Draw(image)
        draw.text((40, 55), 'Atlas library opens at nine.', font=font, fill='black')
        draw.text((40, 135), 'Perpustakaan Atlas ditutup pada hari Ahad.', font=font, fill='black')
        image.save(root / 'image.png')
        doc = fitz.open()
        page = doc.new_page()
        page.insert_text((50, 80), 'Atlas document parsing test', fontsize=22)
        page.insert_text((50, 125), 'English and Bahasa Melayu knowledge sources.', fontsize=16)
        doc.save(root / 'document.pdf')
        doc.close()
        scanned = fitz.open()
        for _ in range(2):
            page = scanned.new_page(width=700, height=180)
            page.insert_image(page.rect, filename=str(root / 'image.png'))
        scanned.save(root / 'scanned.pdf')
        scanned.close()
        write_epub(root / 'handbook.epub')
        results = []
        for filename in ('document.pdf', 'image.png', 'scanned.pdf', 'handbook.epub'):
            output, blocks = parse(root, filename)
            text = '\n'.join(b['text'] for b in blocks)
            if filename == 'document.pdf':
                assert 'atlas' in text.lower() and 'bahasa melayu' in text.lower(), text
                assert all(b.get('page') for b in blocks)
                assert any(b.get('bbox') for b in blocks), 'Expected citation coordinates'
                assert list(output.glob('*.docling.json')) and list(output.glob('*.docling.md'))
                route = 'text_layer'
            elif filename == 'handbook.epub':
                # Structured markup, read in spine order: no OCR model, no page number.
                assert 'atlas library opens at 9 am' in text.lower(), text
                assert 'hari ahad' in text.lower(), text
                assert all(b['kind'] == 'epub' for b in blocks), blocks
                assert all(b.get('page') is None for b in blocks), 'An EPUB has no page numbers'
                assert any(b.get('section') == 'Opening hours' for b in blocks), blocks
                assert not list(output.glob('page-*.png')), 'An EPUB renders no page images'
                # A whole-document pass has no page, so its sidecars are not page-numbered.
                assert (output / 'document.docling.json').exists()
                assert (output / 'document.docling.md').exists()
                route = 'document_backend'
            else:
                # No text layer: there is nothing to read, so the page is escalated by the worker.
                assert blocks == [], ('Expected no local text for ' + filename, text)
                route = 'ocr_model'
            results.append({'input': filename, 'blocks': len(blocks), 'route': route,
                            'text': text[:120]})
        print(json.dumps({'result': 'PASS',
                          'parser': 'Docling text layer and document backends (no OCR)',
                          'ocr_engine': 'local llama.cpp model for pages without a text layer',
                          'device': 'CPU', 'results': results}, ensure_ascii=False))


if __name__ == '__main__':
    main()
