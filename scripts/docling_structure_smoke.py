"""Local Docling table-mode and real checkpoint reuse acceptance (no cloud calls)."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import pymupdf


def main():
    storage = Path(os.getenv('STORAGE_DIR', '/app/data')).resolve()
    with tempfile.TemporaryDirectory(prefix='docling-table-', dir=storage) as directory:
        root = Path(directory)
        source = root / 'table.pdf'
        document = pymupdf.open()
        page = document.new_page(width=600, height=350)
        page.insert_text((40, 35), 'Atlas Library Opening Hours', fontsize=20)
        left, top, width, row_height = 40, 65, 520, 60
        for index in range(5):
            y = top + index * row_height
            page.draw_line((left, y), (left + width, y), color=(0, 0, 0), width=1.5)
        for x in (left, left + 240, left + width):
            page.draw_line((x, top), (x, top + 4 * row_height), color=(0, 0, 0), width=1.5)
        for index, (day, hours) in enumerate([
            ('Day', 'Opening time'), ('Monday', '9:00 AM'), ('Tuesday', '9:00 AM'), ('Sunday', 'Closed')]):
            y = top + index * row_height + 35
            page.insert_text((left + 15, y), day, fontsize=18)
            page.insert_text((left + 255, y), hours, fontsize=18)
        document.save(source)
        document.close()
        output = root / 'artifacts'
        output.mkdir()
        environment = dict(os.environ, OCR_PDF_MODE='structure')
        command = [sys.executable, '-m', 'app.ocr', str(source), str(output)]
        subprocess.run(command, check=True, timeout=1200, env=environment)
        blocks = json.loads((output / 'ocr-result.json').read_text())
        tables = [b for b in blocks if b.get('block_type') == 'table']
        assert tables, 'Expected Docling to reconstruct the synthetic grid as a table'
        assert 'Monday' in '\n'.join(b['text'] for b in tables), tables
        checkpoint = output / 'ocr-pages' / 'page-000001.json'
        assert json.loads(checkpoint.read_text())['parser'].startswith('docling:')
        paths = [checkpoint, output / 'page-1.docling.json', output / 'page-1.docling.md']
        before = [p.stat().st_mtime_ns for p in paths]
        subprocess.run(command, check=True, timeout=1200, env=environment)
        assert [p.stat().st_mtime_ns for p in paths] == before, 'Retry recomputed a completed page'
        print(json.dumps({'result': 'PASS', 'parser': 'Docling', 'mode': 'structure',
                          'table_blocks': len(tables), 'table_markdown': tables[0]['text'],
                          'real_page_checkpoint_reused': True}))


if __name__ == '__main__':
    main()
