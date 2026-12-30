"""Isolated, page-bounded Docling text-layer parser with OCR progress/checkpoints.

This pass never OCRs: it reads the document's own text, which is both cheaper and better
than OCR when a document has one. Pages without a text layer (scanned pages, uploaded
images) produce no blocks here and are escalated to a local Ollama OCR model by the
worker. Tesseract is no longer used anywhere.

PDFs are read one rendered page at a time with page/section/coordinate provenance. EPUB,
Word, PowerPoint and Excel files have their own Docling backends: EPUB and Word are
non-paginated, so they are read whole in reading order and carry no page numbers, while
PowerPoint slides and Excel sheets keep real page numbers. Those backends are plain
document parsers, so they load no layout, table or OCR models at all.
"""
import json
import os
import re
import sys
import time
from pathlib import Path

PARSER = 'docling:2.134.0:document:v4'

# Formats parsed by a declarative Docling backend instead of the paginated PDF pipeline.
# The value is the InputFormat member name, so the format itself is named in one place.
DOCLING_FORMATS = {'.epub': 'epub', '.docx': 'docx', '.pptx': 'pptx', '.xlsx': 'xlsx'}
# Kind -> extension, for callers that hold a source row rather than a file name.
KIND_SUFFIXES = {kind: suffix for suffix, kind in DOCLING_FORMATS.items()}
# Format MIME types, kept here so the parser and the worker agree on what has to be
# registered in the process MIME-type database before docling can name the document.
ARCHIVE_MIMETYPES = {'.epub': 'application/epub+zip',
                     '.docx': 'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
                     '.pptx': 'application/vnd.openxmlformats-officedocument.presentationml.presentation',
                     '.xlsx': 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet'}
# Formats whose backend reports no page count: they are read in one pass.
UNPAGINATED_FORMATS = {'.epub', '.docx'}
# Artifact label for a whole-document pass, which is how a document with no pages is named.
WHOLE_DOCUMENT = 'original'


def atomic_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False), encoding='utf-8')
    temporary.replace(path)


def artifact_label(suffix):
    """Name the artifact a page's blocks belong to.

    The worker and this parser must agree on this label or every checkpoint is rejected,
    so both call this function rather than building the name themselves.
    """
    if suffix == '.pdf':
        return None  # per page: page-N.png
    if suffix in DOCLING_FORMATS:
        return WHOLE_DOCUMENT
    return 'image.png'


def source_kind(suffix):
    """Chunk kind for a format. PDFs and images stay 'ocr': they are routed to the model."""
    return suffix.lstrip('.') if suffix in DOCLING_FORMATS else 'ocr'


def parse_mode(kind):
    """The parser mode a source kind is parsed under, matching what the subprocess chooses."""
    return os.getenv('OCR_PDF_MODE', 'text') if kind == 'pdf' else 'text'


def parse_cache_args(kind):
    """What a source kind's cached parse must look like to still be this format's own output."""
    # A source kind is one of pdf, image, or a document format. Only the last group is in the
    # extension table, so each group's own extension is named rather than assumed.
    suffix = '.pdf' if kind == 'pdf' else KIND_SUFFIXES.get(kind, '')
    return dict(mode=parse_mode(kind), kind=source_kind(suffix),
                whole_document=suffix in UNPAGINATED_FORMATS,
                # An uploaded image is read in the worker rather than parsed here, so it is the
                # one source that records no checkpoint.
                records_checkpoints=kind != 'image',
                label=artifact_label(suffix))


def document_page_count(path, suffix, max_pages):
    """How many units a paginated document format holds, clipped to the configured bound.

    The count comes from the same library Docling's backend uses to open the file, so a
    caller can iterate exactly the pages that exist instead of probing past the end.
    """
    if suffix == '.pptx':
        from pptx import Presentation
        units = len(Presentation(str(path)).slides)
    else:
        from openpyxl import load_workbook
        workbook = load_workbook(str(path), read_only=True)
        try:
            units = len(workbook.sheetnames)
        finally:
            workbook.close()
    return min(units, max_pages)


def docling_option(kind):
    """Docling's own default option for a declarative format.

    These formats use SimplePipeline with their backend and no model weights, so the default
    option is exactly what is wanted; naming the option with the format keeps one source of
    truth for which backend parses which container. The lookup only runs for a declarative
    format, so no PDF pipeline (and no model) is ever constructed for an EPUB.
    """
    from docling.document_converter import _get_default_option
    return _get_default_option(format=kind)


def ensure_mimetype(mimetype, extension):
    """Make sure an input format's own MIME type is registered before docling validates it.

    Docling's `DocumentOrigin` accepts a mimetype only when it is in the process MIME-type
    database, and CPython has no built-in mapping for `application/epub+zip` (its `mimetypes`
    module guesses nothing for `.epub`). Without this the EPUB backend parses the book and
    then fails while naming it, so the process database is taught the mapping first.
    """
    import mimetypes
    # A bare extension is read as a file name by `guess_type`, so the probe carries one.
    probe = f'probe{extension}'
    if mimetypes.guess_type(probe)[0] == mimetype:
        return
    mimetypes.add_type(mimetype, extension)
    # `add_type` writes `types_map`, but `guess_type` may already be serving a loaded snapshot
    # that still lacks the new mapping, so that snapshot is dropped and rebuilt on next use.
    mimetypes._db = None


def create_converter(mode, threads, suffix='.pdf', max_pages=None):
    """Build a converter for one input format with OCR and VLM enrichment disabled.

    `max_pages` is not consumed here: docling takes that bound per conversion, not per
    converter, so it is applied in parse_page where the conversion actually happens.
    """
    from docling.datamodel.base_models import InputFormat
    from docling.document_converter import DocumentConverter
    if suffix in DOCLING_FORMATS:
        # A declarative backend parses the document directly and no pipeline options are
        # supplied, so docling's SimplePipeline defaults apply and no model is loaded.
        kind = getattr(InputFormat, DOCLING_FORMATS[suffix].upper())
        ensure_mimetype(ARCHIVE_MIMETYPES[suffix], suffix)
        option = docling_option(kind)
        converter = DocumentConverter(allowed_formats=[kind], format_options={kind: option})
        converter.initialize_pipeline(kind)
        return converter
    from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions
    from docling.datamodel.pipeline_options import PdfPipelineOptions, TableFormerMode
    from docling.document_converter import PdfFormatOption
    options = PdfPipelineOptions(
        accelerator_options=AcceleratorOptions(device=AcceleratorDevice.CPU, num_threads=threads),
        do_ocr=False, do_table_structure=mode == 'structure',
        do_picture_description=False, do_picture_classification=False,
        do_code_enrichment=False, do_formula_enrichment=False,
        generate_page_images=False, generate_picture_images=False,
        ocr_batch_size=1, layout_batch_size=1, table_batch_size=1, queue_max_size=2,
    )
    options.table_structure_options.mode = TableFormerMode.FAST
    converter = DocumentConverter(allowed_formats=[InputFormat.PDF], format_options={
        InputFormat.PDF: PdfFormatOption(pipeline_options=options),
    })
    converter.initialize_pipeline(InputFormat.PDF)
    return converter


# Docling puts right-aligned dates and footer-like lines in its furniture layer and omits that
# layer from iterate_items() by default. On a real CV its layout model labelled the final SPM
# line and a date as page_footer, so those facts disappeared from the index entirely. Keep
# substantive furniture text while still discarding bare page numbers and symbol-only footers.
FURNITURE_LABELS = {'page_header', 'page_footer'}
PAGE_NUMBER = re.compile(r'(?i)^(?:page\s*)?\d{1,4}(?:\s*(?:of|/)\s*\d{1,4})?$')
MERGEABLE_ROW_LABELS = {'text', 'list_item', 'page_header', 'page_footer', 'caption', 'footnote'}


def _acceptable_furniture(text):
    stripped = text.strip()
    if not any(ch.isalpha() for ch in stripped):
        return False
    return not PAGE_NUMBER.fullmatch(stripped)


def _provenance_box(prov, document):
    doc_page = document.pages.get(prov.page_no)
    if doc_page is None or prov.bbox is None:
        return None
    # Docling can use bottom-left coordinates; previews expect top-left.
    return list(prov.bbox.to_top_left_origin(doc_page.size.height).as_tuple())


def _span_bounds(prov):
    span = getattr(prov, 'charspan', None)
    if span is None:
        return None
    try:
        start, end = int(span[0]), int(span[1])
    except (TypeError, ValueError, IndexError):
        return None
    return start, end


def _vertical_overlap(a, b):
    return min(a[3], b[3]) - max(a[1], b[1]) > 0


def _same_row(boxes):
    return all(_vertical_overlap(a, b) for index, a in enumerate(boxes)
               for b in boxes[index + 1:])


def _item_segments(item, label, text, document):
    """Split a text item whose provenance spans visually separate regions.

    Docling can merge two different rows or cells into one text item. Measured on a PDF CV,
    the first education row's right-aligned date was appended to the next row's institution,
    producing a false "Universiti Tenaga Nasional ... April 2026 - May 2026". Each provenance
    entry carries the character span and box of one region, so non-aligned regions become
    separate blocks while segments sharing one visual row stay together.
    """
    provenance = list(getattr(item, 'prov', []) or [])
    if label == 'table' or len(provenance) < 2:
        return [(text, _provenance_box(provenance[0], document) if provenance else None)]
    boxes = [_provenance_box(prov, document) for prov in provenance]
    spans = [_span_bounds(prov) for prov in provenance]
    valid = (all(box is not None for box in boxes) and all(span is not None for span in spans)
             and all(0 <= start < end <= len(text) for start, end in spans))
    if not valid or _same_row([box for box in boxes if box is not None]):
        return [(text, boxes[0] if boxes else None)]
    segments = []
    for box, (start, end) in zip(boxes, spans):
        fragment = text[start:end].strip()
        if fragment:
            segments.append((fragment, box))
    return segments or [(text, boxes[0])]


def _union_box(a, b):
    return [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]


def _row_overlap_ratio(a, b):
    overlap = min(a[3], b[3]) - max(a[1], b[1])
    if overlap <= 0:
        return 0.0
    return overlap / max(min(a[3] - a[1], b[3] - b[1]), 1e-6)


def _looks_multi_column(blocks, width):
    total = left = right = 0
    for block in blocks:
        box = block.get('bbox')
        if box is None:
            continue
        size = len(block['text'].strip())
        if not size:
            continue
        total += size
        # Full-width lines cross the page's middle and say nothing about columns. Only blocks
        # that sit wholly on one side of the gutter count towards a two-column layout.
        if box[2] <= width * 0.55:
            left += size
        elif box[0] >= width * 0.45:
            right += size
    # Real two-column pages put substantial text on both sides of the gutter. A few
    # right-aligned dates do not, so single-column pages are safe to reorder into visual rows.
    return total > 0 and left > 0.25 * total and right > 0.25 * total


def _order_page_blocks(blocks, width):
    """Restore top-to-bottom reading order and rejoin pieces that share one visual row.

    Docling's reading-order groups can place a right-aligned date at the end of the page or
    merge it across rows. Single-column pages are sorted by visual rows and left-to-right
    within each row; genuine multi-column pages keep Docling's column-aware order. Two prose
    fragments on the same row (institution + date) are joined so retrieval keeps them attached.
    """
    if width is None or len(blocks) < 2 or any(block.get('bbox') is None for block in blocks):
        return blocks
    if _looks_multi_column(blocks, width):
        return blocks
    rows = []
    for block in sorted(blocks, key=lambda item: (item['bbox'][1], item['bbox'][0])):
        box = block['bbox']
        for row in rows:
            if _row_overlap_ratio(box, row['box']) >= 0.5:
                row['blocks'].append(block)
                row['box'] = _union_box(row['box'], box)
                break
        else:
            rows.append({'box': box, 'blocks': [block]})
    rows.sort(key=lambda row: (row['box'][1], row['box'][0]))
    ordered = []
    for row in rows:
        parts = sorted(row['blocks'], key=lambda item: item['bbox'][0])
        if (len(parts) == 2 and all(part['block_type'] in MERGEABLE_ROW_LABELS for part in parts)
                and all(part['text'].strip() for part in parts)):
            left, right = parts
            ordered.append(dict(left, text=left['text'].strip() + ' ' + right['text'].strip(),
                                bbox=_union_box(left['bbox'], right['bbox'])))
        else:
            ordered.extend(parts)
    return ordered


def blocks_from_document(document, page, artifact, kind='ocr'):
    """Adapt Docling reading-order items to the existing citation/chunk schema.

    Documents parsed by a declarative backend carry no page images, so their blocks keep the
    page they are labelled with and no coordinates; the section heading is what a citation
    shows instead. The caller passes `page=None` for a document that has no pages, because the
    HTML-derived backends write a placeholder page number that must not reach a citation.
    """
    blocks, width = [], None
    try:
        items = document.iterate_items(included_content_layers={'body', 'furniture'})
    except TypeError:
        # Lightweight test doubles may not accept Docling's content-layer filter.
        items = document.iterate_items()
    for item, _level in items:
        label = getattr(item.label, 'value', str(item.label))
        if label == 'table':
            text = item.export_to_markdown(doc=document)
        else:
            text = getattr(item, 'text', '')
        if not isinstance(text, str) or not text.strip(): continue
        provenance = getattr(item, 'prov', []) or []
        if width is None and provenance:
            doc_page = document.pages.get(provenance[0].page_no)
            if doc_page is not None:
                width = getattr(getattr(doc_page, 'size', None), 'width', None)
        for fragment, bbox in _item_segments(item, label, text, document):
            if label in FURNITURE_LABELS and not _acceptable_furniture(fragment):
                continue
            blocks.append(dict(text=fragment, page=page, section=None, kind=kind,
                               bbox=bbox, block_type=label, artifact=artifact))
    blocks = _order_page_blocks(blocks, width)
    section = None
    for block in blocks:
        if block['block_type'] in ('title', 'section_header'):
            section = block['text']
        block['section'] = section
    return blocks


def page_checkpoint(path, mode, page, artifact, kind=None):
    """Reject checkpoints from another parser identity, format, mode or page."""
    try:
        value = json.loads(path.read_text(encoding='utf-8'))
        if value.get('parser') != PARSER or value.get('mode') != mode:
            return None
        if kind is not None and value.get('kind') != kind:
            return None
        blocks = value['blocks']
        if not isinstance(blocks, list): return None
        if not all(isinstance(b, dict) and isinstance(b.get('text'), str)
                   and b.get('page') == page and b.get('artifact') == artifact for b in blocks):
            return None
        return blocks
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None


def parse_cached(artifacts, mode, kind, whole_document, label, records_checkpoints=True):
    """A cached whole parse, but only while this format would still produce it.

    Checkpoints have always carried a parser identity, but a recorded result carries only its
    blocks, so a format change could leave a stale result in place for ever: the worker would
    trust it, extract nothing, and fail identically on every retry. The recorded checkpoints are
    therefore cross-checked against the result, and a disagreement reports "parse again" rather
    than reusing output this parser would no longer write.
    """
    try:
        blocks = json.loads((Path(artifacts)/'ocr-result.json').read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None
    if not isinstance(blocks, list): return None
    recorded, recorded_files = [], 0
    for index, path in enumerate(sorted((Path(artifacts)/'ocr-pages').glob('page-*.json')), 1):
        # A PDF records one checkpoint per rendered page; a whole-document source records one
        # with no page at all, and an image records none, which leaves nothing to disagree with.
        expected_page = None if whole_document else index
        expected_artifact = label or f'page-{index}.png'
        entry = page_checkpoint(path, mode, expected_page, expected_artifact, kind)
        if entry is None: return None
        recorded.extend(entry)
        recorded_files += 1
    # A result with no checkpoint file behind it is unverifiable, so it is not reused: silence
    # here would be how a stale or hand-edited result survived for ever. An empty parse that did
    # record its checkpoint is a different thing and is reused normally.
    if records_checkpoints and not recorded_files: return None
    return blocks if blocks == recorded else None


def parse_page(converter, path, output_path, page, artifact, kind='ocr', max_pages=None):
    """Read one page's (or one whole document's) own text. A page without one yields no blocks.

    A `None` page means the whole document is read in one pass: EPUB and Word have no page
    count, and a page range would silently select nothing. The page stays None through the
    blocks so a citation shows the chapter heading rather than the placeholder page number the
    HTML-derived backends write. The page bound travels with the conversion, not the converter.
    """
    from docling.datamodel.base_models import ConversionStatus
    limits = {} if max_pages is None else {'max_num_pages': int(max_pages)}
    if page is None:
        result = converter.convert(path, raises_on_error=True, **limits)
    else:
        result = converter.convert(path, page_range=(page, page), raises_on_error=True, **limits)
    if result.status != ConversionStatus.SUCCESS:
        # A partial result must never become a successful, durable page checkpoint.
        raise RuntimeError('Docling page conversion did not complete')
    document = result.document
    blocks = blocks_from_document(document, page, artifact, kind)
    # Sidecar artifacts keep the page they describe; a whole-document pass has no page number.
    stem = 'document' if page is None else f'page-{page}'
    atomic_json(output_path / f'{stem}.docling.json', document.export_to_dict())
    markdown_path = output_path / f'{stem}.docling.md'
    temporary = markdown_path.with_suffix('.tmp')
    temporary.write_text(document.export_to_markdown(), encoding='utf-8')
    temporary.replace(markdown_path)
    return blocks


def main():
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    cache = Path(os.getenv('OCR_CACHE_DIR', './cache'))
    os.environ.setdefault('DOCLING_CACHE_DIR', str(cache / 'docling'))
    os.environ.setdefault('HF_HOME', str(cache / 'huggingface'))
    threads = max(1, min(16, int(os.getenv('OCR_CPU_THREADS', '4'))))
    os.environ['OMP_NUM_THREADS'] = str(threads)
    os.environ['OMP_THREAD_LIMIT'] = str(threads)
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    input_path, output_path = Path(sys.argv[1]), Path(sys.argv[2])
    output_path.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = output_path / 'ocr-pages'
    checkpoint_dir.mkdir(exist_ok=True)
    suffix = input_path.suffix.lower()
    is_pdf = suffix == '.pdf'
    is_document = suffix in DOCLING_FORMATS
    unpaginated = suffix in UNPAGINATED_FORMATS
    mode = os.getenv('OCR_PDF_MODE', 'text') if is_pdf else 'text'
    if mode not in ('text', 'structure'): raise ValueError('Invalid OCR_PDF_MODE')
    kind = source_kind(suffix)
    label = artifact_label(suffix)
    max_pages = int(os.getenv('MAX_PDF_PAGES', '1000'))
    doc, converter = None, None
    all_blocks, completed = [], 0
    try:
        if is_pdf:
            import pymupdf
            doc = pymupdf.open(input_path)
            total = len(doc)
            if total > max_pages: raise ValueError('Too many pages')
        elif is_document and not unpaginated:
            total = document_page_count(input_path, suffix, max_pages)
            if not total: raise ValueError('No pages')
        else:
            # An image has no text layer, so the worker escalates it to the OCR model. A
            # non-paginated document (EPUB, Word) is read whole in one pass.
            total = 1
        def progress(phase, current_page):
            atomic_json(output_path / 'ocr-progress.json', dict(
                phase=phase, completed=completed, total=total,
                current_page=current_page, updated_at=time.time()))
        for index in range(1, total + 1):
            artifact = f'page-{index}.png' if is_pdf else label
            # A whole-document pass has no page number, so its blocks and its checkpoint both
            # carry none; the index only counts passes and names the checkpoint file.
            block_page = None if unpaginated else index
            checkpoint = checkpoint_dir / f'page-{index:06d}.json'
            blocks = page_checkpoint(checkpoint, mode, block_page, artifact, kind)
            if blocks is None:
                progress('loading_models' if converter is None else 'ocr', index)
                if is_pdf:
                    image_path = output_path / artifact
                    if not image_path.exists():
                        # Standalone smoke invocations lack the parent's page previews.
                        pdf_page = doc[index - 1]
                        if pdf_page.rect.width * pdf_page.rect.height * 2.25 > int(os.getenv('MAX_IMAGE_MEGAPIXELS', '40')) * 1_000_000:
                            raise ValueError('Page exceeds pixel limit')
                        pdf_page.get_pixmap(matrix=pymupdf.Matrix(1.5, 1.5)).save(image_path)
                    from PIL import Image
                    with Image.open(image_path) as image:
                        if image.width * image.height > int(os.getenv('MAX_IMAGE_MEGAPIXELS', '40')) * 1_000_000:
                            raise ValueError('Page exceeds pixel limit')
                if is_pdf or is_document:
                    if converter is None:
                        converter = create_converter(mode, threads, suffix,
                                                     None if unpaginated else max_pages)
                    progress('ocr', index)
                    blocks = parse_page(converter, input_path, output_path, block_page, artifact,
                                        kind, None if unpaginated else max_pages)
                else:
                    blocks = []
                atomic_json(checkpoint, dict(parser=PARSER, mode=mode, kind=kind, blocks=blocks))
            all_blocks.extend(blocks)
            completed += 1
            progress('ocr', index)
        atomic_json(output_path / 'ocr-result.json', all_blocks)
    finally:
        if doc is not None: doc.close()


if __name__ == '__main__':
    main()
