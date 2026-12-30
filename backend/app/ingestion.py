import asyncio
import json
import os
import re
import sys
import time
import uuid
from pathlib import Path
from bs4 import BeautifulSoup
from PIL import Image
from langchain_text_splitters import RecursiveCharacterTextSplitter
from .config import SafeError
from .ocr import (ARCHIVE_MIMETYPES, KIND_SUFFIXES, ensure_mimetype, parse_cache_args,
                  parse_cached)
from .providers import OCR_PROMPT
from .security import fetch_public


def atomic_json(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value), encoding='utf-8')
    temp.replace(path)


HTML_CONTENT_TAGS = ('h1','h2','h3','h4','p','li','pre','table')
HTML_STRIP_TAGS = ('script','style','nav','noscript','iframe','form','svg','template')
# Structured archive/document formats parsed by their own Docling backend rather than the
# paginated PDF pipeline. They carry no rendered page images, so nothing about them is
# routed to the OCR or visual-description models.
DOCUMENT_KINDS = ('epub','docx','pptx','xlsx')
# A structured pass that captures less than this share of the visible text means the page keeps
# its content somewhere else (typically div/span markup), so the full text is used instead.
HTML_FALLBACK_COVERAGE = 0.5
HTML_FALLBACK_MIN_VISIBLE = 400


def html_blocks(soup):
    """Structured pass: headings set the section, paragraphs/lists/tables become content blocks."""
    blocks, section = [], None
    for el in soup.find_all(list(HTML_CONTENT_TAGS)):
        if el.name.startswith('h'):
            section = el.get_text(' ', strip=True)
        elif not any(p.name in ('li','pre','table') for p in el.parents):
            content = ('\n'.join(' | '.join(cell.get_text(' ',strip=True) for cell in row.find_all(['th','td'])) for row in el.find_all('tr')) if el.name=='table' else el.get_text(' ',strip=True))
            if content.strip():
                blocks.append({'text':content,'section':section,'page':None,'kind':'text'})
    return blocks


def full_text_blocks(soup):
    """Last resort for pages whose text lives outside heading/paragraph tags.

    Div/span built pages (many product and SPA pages) would otherwise index almost nothing.
    Tables keep their row separators so spec grids stay readable; the splitter still bounds
    each chunk, so one large block is acceptable here.
    """
    from bs4 import NavigableString
    for table in soup.find_all('table'):
        rows = '\n'.join(' | '.join(cell.get_text(' ',strip=True) for cell in row.find_all(['th','td'])) for row in table.find_all('tr'))
        if rows.strip(): table.replace_with(NavigableString('\n' + rows + '\n'))
    text = soup.get_text(' ', strip=True)
    return [{'text':text,'section':None,'page':None,'kind':'text'}] if text.strip() else []


def normalise_blocks(blocks):
    """Replace typographic no-break spaces so chunk text, previews and prompts read normally."""
    return [dict(block, text=block['text'].replace('\u00a0', ' ')) for block in blocks]


def text_sections(text, kind):
    if kind in ('html','url'):
        soup = BeautifulSoup(text, 'html.parser')
        for el in soup(list(HTML_STRIP_TAGS)): el.decompose()
        blocks = html_blocks(soup)
        visible = soup.get_text(' ', strip=True)
        covered = sum(len(b['text']) for b in blocks)
        if len(visible) >= HTML_FALLBACK_MIN_VISIBLE and covered < HTML_FALLBACK_COVERAGE*len(visible):
            fallback = full_text_blocks(soup)
            if fallback and len(fallback[0]['text']) > covered: return normalise_blocks(fallback)
        return normalise_blocks(blocks or full_text_blocks(soup))
    blocks, section, lines = [], None, []
    for line in text.splitlines():
        if re.match(r'^#{1,6}\s', line):
            if lines: blocks.append({'text':'\n'.join(lines),'section':section,'page':None,'kind':'text'})
            section, lines = line.lstrip('#').strip(), [line.lstrip('#').strip()]
        else: lines.append(line)
    if lines: blocks.append({'text':'\n'.join(lines),'section':section,'page':None,'kind':'text'})
    return blocks


def informative_chunk(text, kind):
    """Drop OCR artefacts that carry no retrievable meaning.

    Scanned illustrations yield stray glyphs per layout cell ('A', '*', '='); indexing them
    wastes retrieval slots and produces evidence no answer can be grounded in. Text sources are
    left untouched so short but intentional Markdown/HTML files still index.
    """
    if kind != 'ocr':
        return True
    stripped = text.strip()
    if len(stripped) < 12:
        return False
    if sum(c.isalpha() for c in stripped) < 8:
        return False
    return bool(re.search(r'[^\W\d_]{3}', stripped, re.UNICODE))


def chunks_from_blocks(blocks):
    splitter = RecursiveCharacterTextSplitter(chunk_size=1200, chunk_overlap=150)
    return [dict(block,text=text) for block in blocks for text in splitter.split_text(block['text'])
            if text.strip() and informative_chunk(text, block.get('kind', 'text'))]


def point_id(source_id, revision, index):
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f'local-rag:{source_id}:{revision}:{index}'))


def parse_ocr_progress(value, max_pages):
    """Accept only bounded counters; never inspect OCR content or child errors."""
    if not isinstance(value, dict) or value.get('phase') not in ('loading_models', 'ocr'):
        return None
    def counter(name):
        raw = value.get(name, 0)
        if isinstance(raw, bool):
            return 0
        if isinstance(raw, int):
            return max(0, raw)
        if isinstance(raw, str) and re.fullmatch(r'[0-9]{1,10}', raw):
            return int(raw)
        return 0
    total = min(counter('total'), max(0, int(max_pages)))
    completed = min(counter('completed'), total)
    current_page = min(counter('current_page'), total)
    if value['phase'] == 'loading_models' or not total:
        return 'loading_ocr_models', 10
    current_page = max(1, current_page)
    return f'ocr_page_{current_page}_of_{total}', min(35, 10+25*completed/total)


def reusable_png(path, max_pixels):
    try:
        with Image.open(path) as image:
            valid = image.format == 'PNG' and 0 < image.width*image.height <= max_pixels
            image.verify()
            return valid
    except (OSError, ValueError, Image.DecompressionBombError):
        return False


def page_ink_percent(path):
    """Share of visibly dark pixels on a rendered page, or None when it cannot be read."""
    try:
        with Image.open(path) as image:
            histogram = image.convert('L').histogram()
    except (OSError, ValueError, Image.DecompressionBombError):
        return None
    total = sum(histogram)
    return 100 * sum(histogram[:200]) / total if total else 0.0


class Worker:
    def __init__(self, db, cfg, providers):
        self.db, self.cfg, self.providers = db,cfg,providers
        self.process = None
        self.stopping = False
        self.task = None

    def path(self, source):
        return self.cfg.storage / 'sources' / source['id']

    def remove_local(self, source_id, revision=0):
        """Verify absolute deletion targets and preserve every live revision/original."""
        import shutil
        try:
            if str(uuid.UUID(source_id)) != source_id:
                raise ValueError()
        except (ValueError, TypeError, AttributeError):
            raise SafeError('Unsafe cleanup identity.') from None
        storage = self.cfg.storage.resolve()
        base_path = self.cfg.storage/'sources'
        base = base_path.resolve()
        if base_path.is_symlink() or base != storage/'sources':
            raise SafeError('Unsafe cleanup storage path.')
        target = base/source_id
        resolved = target.resolve()
        if target.is_symlink() or resolved != target or resolved.parent != base:
            raise SafeError('Unsafe cleanup source path.')
        row = self.db.one('SELECT * FROM sources WHERE id=?',(source_id,))
        if not row:
            raise SafeError('Cleanup source identity unavailable.')
        if not revision:
            if not row['deleted']:
                raise SafeError('Cannot remove a live source.')
            if target.exists():
                # Absolute resolved target was verified against the expected UUID directory.
                shutil.rmtree(resolved)
            return
        if not isinstance(revision,int) or revision < 1:
            raise SafeError('Unsafe cleanup revision.')
        if not row['deleted'] and revision in (row['revision'],row['active_revision']):
            raise SafeError('Cannot remove current or active revision.')
        for name in (f'artifacts-{revision}',f'chunks-{revision}.json',f'chunks-{revision}.tmp'):
            asset = target/name
            resolved_asset = asset.resolve()
            if asset.is_symlink() or resolved_asset != asset or resolved_asset.parent != resolved:
                raise SafeError('Unsafe cleanup artifact path.')
            if asset.is_dir():
                shutil.rmtree(resolved_asset)
            elif asset.is_file():
                resolved_asset.unlink()

    async def cleanup_once(self):
        # Local removal never waits for cloud connectivity or cloud retry backoff.
        for item in self.db.all('SELECT * FROM cleanup'):
            try:
                self.remove_local(item['source_id'],item['revision'])
            except (SafeError,OSError):
                # Preserve cleanup identity for a future retry; never expose paths in logs.
                continue
        item = self.db.one('SELECT * FROM cleanup WHERE next_try<=? ORDER BY revision LIMIT 1',(time.time(),))
        if not item:
            return
        try:
            self.remove_local(item['source_id'],item['revision'])
            await self.providers.delete_points(item['source_id'],item['revision'])
            self.db.run('DELETE FROM cleanup WHERE source_id=? AND revision=?',(item['source_id'],item['revision']))
        except Exception:
            self.db.run('UPDATE cleanup SET attempts=attempts+1,next_try=? WHERE source_id=? AND revision=?',
                (time.time()+min(3600,30*2**min(item['attempts'],7)),item['source_id'],item['revision']))

    def current(self, source):
        row = self.db.source(source['id'])
        return row and row['status'] not in ('cancelled',) and row['revision'] == source['revision']

    async def start(self):
        self.task = asyncio.create_task(self.loop())

    async def stop(self):
        self.stopping = True
        if self.process and self.process.returncode is None:
            self.process.kill()
        if self.task:
            self.task.cancel()
            try: await self.task
            except asyncio.CancelledError: pass

    async def loop(self):
        while not self.stopping:
            await self.cleanup_once()
            row = self.db.one("SELECT * FROM sources WHERE deleted=0 AND status='queued' AND next_try<=? ORDER BY created_at LIMIT 1", (time.time(),))
            if not row:
                await asyncio.sleep(.5)
                continue
            try:
                self.db.update_source(row['id'], status='processing', error=None)
                await self.ingest(row)
            except asyncio.CancelledError:
                raise
            except Exception as error:
                if self.current(row):
                    attempts = row['attempts']+1
                    detail = str(error) if isinstance(error,SafeError) else 'Ingestion failed; check provider configuration or retry.'
                    self.db.update_source(row['id'], status='queued' if attempts<3 else 'error',
                        error=detail, attempts=attempts, next_try=time.time()+min(60,2**attempts), stage='retry_wait' if attempts<3 else 'failed')

    def update_progress(self, source, stage, progress):
        row = self.db.source(source['id'])
        if not row or row['status'] == 'cancelled' or row['revision'] != source['revision']:
            return
        progress = max(float(row.get('progress') or 0), progress)
        if row['stage'] != stage or row['progress'] != progress:
            self.db.update_source(source['id'], stage=stage, progress=progress)

    async def run_ocr(self, source, original, artifacts):
        if not self.current(source):
            raise SafeError('Source cancelled.')
        self.update_progress(source, 'loading_ocr_models', 10)
        self.process = await asyncio.create_subprocess_exec(sys.executable,'-m','app.ocr',str(original),str(artifacts),
            stdout=asyncio.subprocess.DEVNULL,stderr=asyncio.subprocess.DEVNULL)
        process = self.process
        started = time.monotonic()
        def report():
            try:
                signal = json.loads((artifacts/'ocr-progress.json').read_text())
            except (OSError, ValueError):
                return
            parsed = parse_ocr_progress(signal, self.cfg.max_pages)
            if parsed:
                self.update_progress(source, *parsed)
        try:
            while process.returncode is None:
                if not self.current(source):
                    raise SafeError('Source cancelled.')
                report()
                if time.monotonic()-started > self.cfg.ocr_timeout:
                    raise SafeError('Parsing timed out. Increase OCR_TIMEOUT_SECONDS or reduce document size; check OCR thread settings and available memory before retrying.')
                try: await asyncio.wait_for(process.wait(), timeout=.5)
                except asyncio.TimeoutError: pass
            if not self.current(source):
                raise SafeError('Source cancelled.')
            report()
            if process.returncode != 0:
                raise SafeError('Document parsing stopped unexpectedly. Check available memory, the Docling model cache and OCR thread settings; retry with a longer timeout or a smaller document.')
            try:
                blocks = json.loads((artifacts/'ocr-result.json').read_text())
            except (OSError, ValueError):
                raise SafeError('OCR result unavailable. Check available memory and OCR installation, then retry.') from None
            self.update_progress(source, 'ocr_complete', 35)
            return blocks
        finally:
            if process.returncode is None:
                process.kill()
                await process.wait()

    async def route_pages(self, source, blocks, images, artifacts):
        """Send pages with missing or unusable text to the local Ollama OCR model.

        A page that produced no text has nothing to judge, so it escalates unconditionally
        unless it is also blank, in which case it is dropped rather than described. A page
        with text escalates only when Jev judges its sample unusable. Results are cached so a
        retried ingestion reuses earlier transcriptions instead of paying again.
        """
        paths = dict(images)
        if not paths:
            return blocks
        collected = {}
        for block in blocks:
            collected.setdefault(block['page'], []).append(block['text'])
        texts = {page: '\n'.join(collected.get(page, [])).strip() for page in paths}
        # A page with no text layer and no ink has nothing to transcribe; sending it to a vision
        # model invites invented commentary, so it is dropped instead of escalated.
        blank = {page for page, path in paths.items()
                 if (coverage := page_ink_percent(path)) is not None
                 and coverage < self.cfg.ocr_blank_page_percent}
        escalate = {page for page, text in texts.items() if not text} - blank
        if self.cfg.jev_ocr_enabled:
            pending = sorted(page for page, text in texts.items() if text)
            for start in range(0, len(pending), self.cfg.jev_ocr_batch_pages):
                batch = pending[start:start + self.cfg.jev_ocr_batch_pages]
                if not self.current(source): return blocks
                self.update_progress(source, f'ocr_route_{start + len(batch)}_of_{len(pending)}', 35)
                scores = await self.providers.judge_extraction(
                    [texts[page][:self.cfg.jev_ocr_sample_chars] for page in batch])
                escalate.update(page for page, score in zip(batch, scores) if score < self.cfg.jev_ocr_min)
        flagged = sorted(escalate)
        attempt = flagged[:self.cfg.jev_ocr_max_pages]
        cache_path = artifacts / 'escalations.json'
        cached = {}
        if cache_path.exists():
            try:
                cached = {item['page']: item for item in json.loads(cache_path.read_text())
                          if isinstance(item, dict) and isinstance(item.get('page'), int)
                          and isinstance(item.get('text'), str)
                          and item.get('model') == self.cfg.ocr_model
                          and item.get('prompt') == OCR_PROMPT}
            except (OSError, ValueError, TypeError, KeyError):
                cached = {}
        replacements = {}
        for index, page in enumerate(attempt, 1):
            if page in cached:
                replacements[page] = cached[page]
                continue
            path = paths.get(page)
            if path is None or not path.exists():
                continue
            if not self.current(source): return blocks
            self.update_progress(source, f'ocr_model_page_{index}_of_{len(attempt)}', 35)
            try:
                text = await self.providers.ocr_page(path)
            except SafeError:
                # Losing a usable first-pass page to a failed OCR call would be worse than
                # leaving it alone, so the route degrades instead of failing ingestion.
                continue
            if not text.strip():
                continue
            replacements[page] = {'page': page, 'model': self.cfg.ocr_model,
                                  'prompt': OCR_PROMPT, 'text': text}
            cached[page] = replacements[page]
            atomic_json(cache_path, [cached[key] for key in sorted(cached)])
        if not replacements:
            return [block for block in blocks if block.get('page') not in blank]
        rebuilt = []
        for page in sorted(paths):
            if page in replacements:
                rebuilt.append({'text': replacements[page]['text'], 'page': page, 'section': None,
                                'kind': 'ocr', 'bbox': None, 'block_type': 'ocr_model',
                                'artifact': paths[page].name, 'parser': replacements[page]['model']})
            else:
                rebuilt.extend(block for block in blocks if block.get('page') == page)
        rebuilt.extend(block for block in blocks if block.get('page') not in paths)
        return [block for block in rebuilt if block.get('page') not in blank]

    def cached_parse(self, source, artifacts):
        """A parse already on disk, but only while this format would still produce it.

        Checkpoints have always carried a parser identity, but a recorded result carries only its
        blocks: a format change would otherwise leave a stale result in place for ever, extract
        nothing from it, and fail identically on every retry. Returning None means "parse again".
        """
        if not (artifacts/'ocr-result.json').exists():
            return None
        return parse_cached(artifacts, **parse_cache_args(source['kind']))

    async def extract(self, source, root):
        original = root/'original'
        artifacts = root/f"artifacts-{source['revision']}"
        artifacts.mkdir(exist_ok=True)
        if self.cached_parse(source, artifacts) is not None:
            self.update_progress(source, 'ocr_complete', 35)
        if source['kind']=='url' and not original.exists():
            data, mime, final = await fetch_public(source['url'],self.cfg.max_bytes)
            original.write_bytes(data)
            atomic_json(root/'download.json', {'mime':mime,'final_url':final})
        if source['kind'] in ('markdown','html','url'):
            kind = source['kind']
            if kind == 'url':
                mime = json.loads((root/'download.json').read_text())['mime']
                kind = 'html' if 'html' in mime else 'markdown'
            return text_sections(original.read_text(encoding='utf-8', errors='replace'),kind)
        import fitz
        images = []
        if source['kind']=='pdf':
            doc = fitz.open(original)
            try:
                total = len(doc)
                if total>self.cfg.max_pages:
                    raise SafeError('PDF exceeds configured page limit.')
                max_pixels = int(os.getenv('MAX_IMAGE_MEGAPIXELS','40')) * 1_000_000
                for i in range(total):
                    if not self.current(source): return []
                    path = artifacts/f'page-{i+1}.png'
                    if not reusable_png(path, max_pixels):
                        page = doc[i]
                        if page.rect.width * page.rect.height * 2.25 > max_pixels:
                            raise SafeError('PDF page exceeds rendering pixel limit.')
                        pix = page.get_pixmap(matrix=fitz.Matrix(1.5,1.5))
                        pix.save(path)
                        del pix, page
                    images.append((i+1,path))
                    self.update_progress(source, f'rendering_page_{i+1}_of_{total}', 5+5*(i+1)/total)
                    await asyncio.sleep(0)
            finally:
                doc.close()
        elif source['kind'] in DOCUMENT_KINDS:
            # EPUB and Office files are read by their own Docling backend: there is no page to
            # render and no raster text to escalate, so no page images exist for this source.
            # Docling refuses a mimetype the process database does not know, so the mapping is
            # in place before the parser subprocess builds its converter.
            suffix = KIND_SUFFIXES[source['kind']]
            ensure_mimetype(ARCHIVE_MIMETYPES[suffix], suffix)
        else:
            path = artifacts/'image.png'
            try:
                with Image.open(original) as image:
                    if image.width*image.height > int(os.getenv('MAX_IMAGE_MEGAPIXELS','40'))*1_000_000:
                        raise SafeError('Image exceeds pixel limit.')
                    image.convert('RGB').save(path)
            except SafeError: raise
            except Exception: raise SafeError('Invalid or unsupported image.') from None
            images.append((1,path))
        # The parser decides the format from the input file's name, so every non-image source is
        # staged under a name that carries its real extension: the stored file is called
        # `original` and has no suffix at all.
        ocr_input = images[0][1] if images else original
        if source['kind']=='pdf':
            # Ingesting a PDF needs a second link so a checkpointed run can reuse the parse
            # while the original stays untouched for previews and the vision pass.
            ocr_input = root/'ocr-input.pdf'
            if not ocr_input.exists(): os.link(original,ocr_input)
        elif source['kind'] in DOCUMENT_KINDS:
            ocr_input = root/f'ocr-input{KIND_SUFFIXES[source["kind"]]}'
            if not ocr_input.exists():
                try:
                    os.link(original,ocr_input)
                except OSError:
                    # A link can be refused across filesystems or by permissions; the name is
                    # what matters here, so a copy is an acceptable fallback.
                    ocr_input.write_bytes(original.read_bytes())
        if not self.current(source): return []
        blocks = self.cached_parse(source, artifacts)
        if blocks is None:
            blocks = await self.run_ocr(source, ocr_input,artifacts)
        self.update_progress(source, 'ocr_complete', 35)
        if not self.current(source): return []
        if source['kind'] in DOCUMENT_KINDS:
            # These are read from structured markup rather than from a rendered image, so there
            # is nothing to judge page by page and nothing to re-read with a vision model.
            return blocks
        blocks = await self.route_pages(source, blocks, images, artifacts)
        if not self.current(source): return []
        descriptions_path = artifacts/'descriptions.json'
        descriptions = json.loads(descriptions_path.read_text()) if descriptions_path.exists() else []
        vision_limit = max(0,int(os.getenv('MAX_VISION_PAGES','8')))
        if source['kind'] == 'image':
            # An uploaded image has no text layer of its own; the description is its only
            # visual evidence beyond any OCR transcription.
            describe = list(images)
        else:
            # A full-page vision description paraphrases everything it sees, including text.
            # On text-rich pages that duplicates the accurate extracted text with invented
            # conflicts (measured on a PDF CV: wrong phone digit, email domain, university and
            # CGPA), and retrieval cannot tell which copy is authoritative. Describe only pages
            # whose extracted text is too thin to be retrievable on its own.
            min_chars = max(0,int(os.getenv('VISION_DESCRIPTION_MIN_CHARS','200')))
            counts = {}
            for block in blocks:
                block_page = block.get('page')
                if isinstance(block_page, int):
                    counts[block_page] = counts.get(block_page, 0) + len(block.get('text','').strip())
            describe = [(page, path) for page, path in images if counts.get(page, 0) < min_chars]
        vision_images = describe[:vision_limit]
        wanted = {page for page, _ in vision_images}
        # Cached descriptions from an earlier parse are reused only for pages still eligible.
        descriptions = [item for item in descriptions
                        if isinstance(item, dict) and item.get('page') in wanted
                        and isinstance(item.get('text'), str)]
        done = {b['page'] for b in descriptions}
        completed = sum(page in done for page, _ in vision_images)
        for page,path in vision_images:
            if page in done: continue
            if not self.current(source): return []
            self.update_progress(source, f'vision_page_{page}', 35+5*completed/len(vision_images))
            desc = await self.providers.describe(path)
            if not self.current(source): return []
            descriptions.append({'text':desc,'page':page,'section':'Generated visual description','kind':'visual_description','artifact':path.name})
            atomic_json(descriptions_path,descriptions)
            completed += 1
            self.update_progress(source, f'vision_page_{page}', 35+5*completed/len(vision_images))
        return blocks+descriptions

    async def ingest(self, source):
        manifest_key = 'embedding_manifest:'+self.cfg.collection
        existing = self.db.one('SELECT value FROM settings WHERE key=?',(manifest_key,))
        if existing and json.loads(existing['value']) != self.cfg.embedding_model:
            raise SafeError('Embedding model changed. Configure a new dedicated PGVector collection.')
        self.db.run('INSERT OR IGNORE INTO settings VALUES(?,?)',(manifest_key,json.dumps(self.cfg.embedding_model)))
        root = self.path(source)
        cache = root/f"chunks-{source['revision']}.json"
        if cache.exists():
            chunks = json.loads(cache.read_text())
        else:
            if not self.current(source): return
            # A retry that already holds a usable parse must not fall back to 5% progress.
            ocr_cached = self.cached_parse(source, root/f"artifacts-{source['revision']}") is not None
            self.update_progress(source, 'ocr_complete' if ocr_cached else 'extracting', 35 if ocr_cached else 5)
            blocks = await self.extract(source,root)
            if not self.current(source): return
            chunks = chunks_from_blocks(blocks)
            if not chunks: raise SafeError('No readable content was extracted.')
            if len(chunks)>20000: raise SafeError('Extracted content exceeds chunk limit.')
            atomic_json(cache,chunks)
        index = source['checkpoint']
        while index < len(chunks):
            if not self.current(source): return
            batch = chunks[index:index+self.cfg.batch_size]
            self.db.update_source(source['id'],stage='embedding',progress=40+55*index/len(chunks))
            vectors = await self.providers.embed([b['text'] for b in batch])
            # The owner travels with every vector so retrieval can filter inside Qdrant as well as
            # in application code. It is read per batch: a knowledge base can be deleted mid-job,
            # and an empty owner is simply never matched.
            owner = self.db.one('SELECT user_id FROM knowledge_bases WHERE id=?', (source['kb_id'],))
            points = [dict(id=point_id(source['id'],source['revision'],index+j),vector=v,
                payload={'page_content':b['text'],'metadata':dict(b,source_id=source['id'],kb_id=source['kb_id'],name=source['name'],url=source['url'],revision=source['revision'],user_id=(owner or {}).get('user_id'))}) for j,(b,v) in enumerate(zip(batch,vectors))]
            if not self.current(source): return
            await self.providers.upsert(points)
            index += len(batch)
            if not self.current(source): return
            self.db.update_source(source['id'],checkpoint=index,chunk_count=index)
            await asyncio.sleep(0)
        if self.current(source):
            if source['active_revision'] and source['active_revision'] != source['revision']:
                self.db.run('INSERT OR IGNORE INTO cleanup(source_id,revision) VALUES(?,?)',(source['id'],source['active_revision']))
            self.db.update_source(source['id'],status='ready',stage='complete',progress=100,
                active_revision=source['revision'],chunk_count=len(chunks),error=None,attempts=0)
