import json
import sys
from types import SimpleNamespace
import pymupdf
import pytest
from app import ocr


def fake_document():
    class Box:
        def to_top_left_origin(self, height):
            assert height == 100
            return self
        def as_tuple(self): return (1, 2, 10, 20)
    def item(label, text):
        return SimpleNamespace(label=SimpleNamespace(value=label), text=text,
            prov=[SimpleNamespace(page_no=1, bbox=Box())])
    table=item('table', '')
    table.export_to_markdown=lambda doc: '| Day | Opens |\n| --- | --- |\n| Monday | 9 AM |'
    return SimpleNamespace(iterate_items=lambda: iter([
        (item('section_header','Waktu operasi'), 0),
        (item('text','Perpustakaan Atlas'), 0), (table, 0)]),
        pages={1:SimpleNamespace(size=SimpleNamespace(height=100))})


def test_docling_blocks_preserve_page_section_table_and_coordinates():
    blocks=ocr.blocks_from_document(fake_document(),7,'page-7.png')
    assert blocks[1]==dict(text='Perpustakaan Atlas',page=7,section='Waktu operasi',kind='ocr',
        bbox=[1,2,10,20],block_type='text',artifact='page-7.png')
    assert '| Monday | 9 AM |' in blocks[2]['text']
    assert blocks[2]['block_type']=='table' and blocks[2]['page']==7


def test_checkpoint_rejects_invalid_identity_and_old_parser(tmp_path):
    path=tmp_path/'page.json'
    value=dict(mode='text',blocks=[dict(text='text',page=1,artifact='page-1.png')])
    ocr.atomic_json(path,value)
    assert ocr.page_checkpoint(path,'text',1,'page-1.png') is None
    ocr.atomic_json(path,dict(value,parser=ocr.PARSER))
    assert ocr.page_checkpoint(path,'text',1,'page-1.png')
    assert ocr.page_checkpoint(path,'structure',1,'page-1.png') is None
    assert ocr.page_checkpoint(path,'text',2,'page-2.png') is None
    path.write_text('{interrupted')
    assert ocr.page_checkpoint(path,'text',1,'page-1.png') is None
    # A Tesseract-era checkpoint must never be reused as text-layer output.
    ocr.atomic_json(path,dict(value,parser='docling:2.134.0:tesseract-cli:v1'))
    assert ocr.page_checkpoint(path,'text',1,'page-1.png') is None


def test_multi_page_inference_is_bounded_and_resumes(tmp_path,monkeypatch):
    source=tmp_path/'scan.pdf';output=tmp_path/'artifacts'
    pdf=pymupdf.open()
    for i in range(3): pdf.new_page(width=100,height=100)
    pdf.save(source);pdf.close()
    calls=[];constructors=[];updates=[]
    def create(mode,threads,suffix='.pdf',max_pages=None):
        constructors.append((mode,threads,suffix,max_pages))
        return object()
    def parse(converter,path,out,page,artifact,kind='ocr',max_pages=None):
        assert path.suffix=='.pdf', 'The text layer must be read from the PDF, not a rendered image'
        assert artifact==f'page-{page}.png' and kind=='ocr'
        assert max_pages==1000, 'The page bound travels with the conversion'
        calls.append(f'page-{page}')
        if len(calls)==2: raise RuntimeError('Interrupted page')
        return ocr.blocks_from_document(fake_document(),page,artifact)
    monkeypatch.setattr(ocr,'create_converter',create)
    monkeypatch.setattr(ocr,'parse_page',parse)
    monkeypatch.setenv('OCR_PDF_MODE','text')
    monkeypatch.setenv('OCR_CPU_THREADS','4')
    monkeypatch.setattr(sys,'argv',['ocr',str(source),str(output)])
    original=ocr.atomic_json
    def record(path,value):
        if path.name=='ocr-progress.json': updates.append(dict(value))
        original(path,value)
    monkeypatch.setattr(ocr,'atomic_json',record)
    with pytest.raises(RuntimeError,match='Interrupted'): ocr.main()
    assert (output/'ocr-pages/page-000001.json').exists()
    assert not (output/'ocr-result.json').exists()
    assert updates[-1]['current_page']==2 and updates[-1]['completed']==1
    ocr.main()
    assert calls==['page-1','page-2','page-2','page-3']
    blocks=json.loads((output/'ocr-result.json').read_text())
    assert [b['page'] for b in blocks]==[1,1,1,2,2,2,3,3,3]
    assert updates[-1]['completed']==3 and updates[-1]['total']==3
    assert constructors[0]==('text',4,'.pdf',1000)
    before=len(calls);ocr.main()
    assert len(calls)==before, 'Complete checkpoint retry must not invoke inference'


def test_image_sources_have_no_text_layer_and_produce_no_blocks(tmp_path,monkeypatch):
    source=tmp_path/'photo.png';output=tmp_path/'artifacts'
    from PIL import Image
    Image.new('RGB',(20,20)).save(source)
    monkeypatch.setattr(sys,'argv',['ocr',str(source),str(output)])
    ocr.main()
    # Nothing is parsed locally; the worker escalates this page to the OCR model.
    assert json.loads((output/'ocr-result.json').read_text())==[]


def test_docling_converter_reads_pdf_text_layer_without_ocr(monkeypatch):
    captured={}
    class Option(SimpleNamespace):
        def __init__(self,**kwargs):
            super().__init__(**kwargs)
            self.table_structure_options=SimpleNamespace(mode=None)
    class Converter:
        def __init__(self,**kwargs): captured.update(kwargs)
        def initialize_pipeline(self,kind): captured['initialized']=kind
    monkeypatch.setitem(sys.modules,'docling.datamodel.accelerator_options',SimpleNamespace(
        AcceleratorDevice=SimpleNamespace(CPU='cpu'),AcceleratorOptions=Option))
    monkeypatch.setitem(sys.modules,'docling.datamodel.base_models',SimpleNamespace(InputFormat=SimpleNamespace(PDF='pdf')))
    monkeypatch.setitem(sys.modules,'docling.datamodel.pipeline_options',SimpleNamespace(
        PdfPipelineOptions=Option,TableFormerMode=SimpleNamespace(FAST='fast')))
    monkeypatch.setitem(sys.modules,'docling.document_converter',SimpleNamespace(DocumentConverter=Converter,PdfFormatOption=Option))
    ocr.create_converter('structure',4)
    assert captured['allowed_formats']==['pdf'] and captured['initialized']=='pdf'
    options=captured['format_options']['pdf'].pipeline_options
    assert options.accelerator_options.device=='cpu' and options.accelerator_options.num_threads==4
    assert options.do_ocr is False, 'Tesseract must never run'
    assert not hasattr(options,'ocr_options')
    assert options.do_table_structure and options.ocr_batch_size==1 and options.queue_max_size==2
    assert not options.do_picture_description and not options.do_formula_enrichment
    ocr.create_converter('text',4)
    assert not captured['format_options']['pdf'].pipeline_options.do_table_structure


def test_partial_docling_conversion_is_not_checkpointed(tmp_path,monkeypatch):
    monkeypatch.setitem(sys.modules,'docling.datamodel.base_models',SimpleNamespace(ConversionStatus=SimpleNamespace(SUCCESS='success')))
    converter=SimpleNamespace(convert=lambda *args,**kwargs:SimpleNamespace(status='partial_success'))
    with pytest.raises(RuntimeError,match='did not complete'):
        ocr.parse_page(converter,tmp_path/'scan.pdf',tmp_path,1,'page-1.png')
    assert not list(tmp_path.iterdir())


def document_without_pages():
    """What a declarative backend returns: items with provenance but no page geometry."""
    def item(label, text):
        return SimpleNamespace(label=SimpleNamespace(value=label), text=text, prov=[])
    table=item('table', '')
    table.export_to_markdown=lambda doc: '| Day | Opens |\n| --- | --- |\n| Monday | 9 AM |'
    return SimpleNamespace(iterate_items=lambda: iter([
        (item('section_header','Waktu operasi'),0), (item('text','Perpustakaan Atlas'),0),
        (table,0)]), pages={})


@pytest.mark.parametrize('suffix,kind',[('.epub','epub'),('.docx','docx')])
def test_document_blocks_keep_their_kind_and_carry_no_page_or_box(suffix,kind):
    blocks=ocr.blocks_from_document(document_without_pages(),None,ocr.artifact_label(suffix),kind)
    assert [b['kind'] for b in blocks]==[kind]*3
    assert all(b['page'] is None and b['bbox'] is None for b in blocks)
    assert blocks[0]['section']=='Waktu operasi' and blocks[1]['text']=='Perpustakaan Atlas'
    assert '| Monday | 9 AM |' in blocks[2]['text']
    assert ocr.source_kind(suffix)==kind


def test_epub_mimetype_is_registered_before_docling_can_reject_it(monkeypatch):
    """Docling validates `DocumentOrigin.mimetype` against the process MIME database.

    Whether a host maps `.epub` depends on its `/etc/mime.types`, so the registration has to be
    a no-op where the mapping exists and a real registration where it does not.
    """
    import mimetypes
    captured={}
    class Option(SimpleNamespace):
        def __init__(self,**kwargs): super().__init__(**kwargs)
    class Converter:
        def __init__(self,**kwargs): captured.update(kwargs)
        def initialize_pipeline(self,kind): captured['initialized']=kind
    monkeypatch.setitem(sys.modules,'docling.datamodel.base_models',SimpleNamespace(
        InputFormat=SimpleNamespace(EPUB='epub')))
    monkeypatch.setitem(sys.modules,'docling.document_converter',SimpleNamespace(
        DocumentConverter=Converter,_get_default_option=lambda format:Option(backend='epub')))
    # Creating a converter is exactly where registration must already have happened.
    registration=[]
    real_ensure=ocr.ensure_mimetype
    def ensure(mimetype,extension):
        registration.append((mimetype,extension))
        real_ensure(mimetype,extension)
    monkeypatch.setattr(ocr,'ensure_mimetype',ensure)
    ocr.create_converter('text',4,'.epub')
    assert registration==[('application/epub+zip','.epub')]
    assert captured['initialized']=='epub'

    # On a host without the mapping the function must register it, in both views of the
    # database: `add_type` alone leaves the snapshot `guess_type` serves unchanged.
    known=mimetypes.types_map.get('.epub')
    previous=mimetypes._db
    try:
        mimetypes.types_map.pop('.epub',None)
        mimetypes._db=None
        ocr.ensure_mimetype(ocr.ARCHIVE_MIMETYPES['.epub'],'.epub')
        assert mimetypes.guess_type('probe.epub')[0]=='application/epub+zip'
        assert mimetypes.types_map['.epub']=='application/epub+zip'
        # Repeating the call, and calling it for a format the system already knows, changes
        # nothing.
        before=dict(mimetypes.types_map)
        ocr.ensure_mimetype(ocr.ARCHIVE_MIMETYPES['.epub'],'.epub')
        ocr.ensure_mimetype(ocr.ARCHIVE_MIMETYPES['.docx'],'.docx')
        assert mimetypes.types_map==before
        # A host with no mapping at all must take the registration branch. The probe is what
        # decides, so it is the probe that is made to report nothing here.
        mimetypes.types_map.pop('.epub',None)
        mimetypes._db=None
        real_guess=mimetypes.guess_type
        monkeypatch.setattr(mimetypes,'guess_type',lambda probe: (None,None))
        ocr.ensure_mimetype(ocr.ARCHIVE_MIMETYPES['.epub'],'.epub')
        monkeypatch.setattr(mimetypes,'guess_type',real_guess)
        assert mimetypes.types_map['.epub']=='application/epub+zip'
        assert mimetypes.guess_type('probe.epub')[0]=='application/epub+zip'
    finally:
        if known is None: mimetypes.types_map.pop('.epub',None)
        else: mimetypes.types_map['.epub']=known
        mimetypes._db=previous


def test_document_kinds_have_a_mimetype_and_an_extension():
    """The worker looks a format up by kind, so the two tables must describe the same formats."""
    assert set(ocr.ARCHIVE_MIMETYPES)==set(ocr.DOCLING_FORMATS)==set(ocr.KIND_SUFFIXES.values())
    assert ocr.KIND_SUFFIXES=={kind:suffix for suffix,kind in ocr.DOCLING_FORMATS.items()}
    assert ocr.ARCHIVE_MIMETYPES['.epub']=='application/epub+zip'
    for suffix in ocr.DOCLING_FORMATS:
        assert ocr.ARCHIVE_MIMETYPES[suffix].startswith('application/')


def test_document_formats_are_labelled_and_kept_out_of_the_ocr_route():
    """The chunk kind decides routing, so only PDFs and images may be labelled 'ocr'."""
    for suffix in ('.pdf','.png','.jpg','.webp'):
        assert ocr.source_kind(suffix)=='ocr', suffix
    assert ocr.artifact_label('.pdf') is None
    assert ocr.artifact_label('.epub')==ocr.WHOLE_DOCUMENT==ocr.artifact_label('.docx')
    assert ocr.artifact_label('.png')=='image.png'
    assert ocr.UNPAGINATED_FORMATS=={'.epub','.docx'}
    assert set(ocr.DOCLING_FORMATS)=={'.epub','.docx','.pptx','.xlsx'}


def test_document_converter_uses_its_own_backend_and_loads_no_pdf_models(monkeypatch):
    captured={}
    class Option(SimpleNamespace):
        def __init__(self,**kwargs): super().__init__(**kwargs)
    class Converter:
        def __init__(self,**kwargs): captured.update(kwargs)
        def initialize_pipeline(self,kind): captured['initialized']=kind
    defaults={}
    def default_option(format):
        defaults.setdefault(format,Option(backend=f'{format}-backend'))
        return defaults[format]
    monkeypatch.setitem(sys.modules,'docling.datamodel.base_models',SimpleNamespace(
        InputFormat=SimpleNamespace(PDF='pdf',EPUB='epub',DOCX='docx')))
    monkeypatch.setitem(sys.modules,'docling.document_converter',SimpleNamespace(
        DocumentConverter=Converter,_get_default_option=default_option))
    ocr.create_converter('text',4,'.epub',1000)
    assert captured['allowed_formats']==['epub'] and captured['initialized']=='epub'
    assert captured['format_options']['epub'] is defaults['epub']
    # Docling takes no page bound on the converter, so none is passed to it.
    assert 'max_num_pages' not in captured
    # A declarative backend needs no pipeline options, which is what keeps OCR/layout models
    # out of an EPUB parse entirely.
    assert not hasattr(captured['format_options']['epub'],'pipeline_options')
    captured.clear()
    ocr.create_converter('text',4,'.docx')
    assert captured['allowed_formats']==['docx'] and captured['initialized']=='docx'
    assert 'max_num_pages' not in captured


def parse_block(text, kind, page, artifact):
    """A block shaped like the parser's own output, so a recorded parse can be validated."""
    return dict(text=text, page=page, section=None, kind=kind, bbox=None, block_type='text',
                artifact=artifact)


def test_cached_parse_is_only_reused_while_this_format_would_produce_it(tmp_path):
    """A recorded result carries no parser identity, so its checkpoints are the evidence."""
    artifacts = tmp_path/'artifacts'; artifacts.mkdir()
    whole = [parse_block('Pride and Prejudice', 'epub', None, 'original')]
    ocr.atomic_json(artifacts/'ocr-result.json', whole)
    # A document format always records a checkpoint, so a result without one is not trusted.
    assert ocr.parse_cached(artifacts, **ocr.parse_cache_args('epub')) is None

    # The checkpoint a whole-document EPUB parse records validates its own result.
    checkpoint = artifacts/'ocr-pages/page-000001.json'
    checkpoint.parent.mkdir()
    ocr.atomic_json(checkpoint, dict(parser=ocr.PARSER, mode='text', kind='epub', blocks=whole))
    assert ocr.parse_cached(artifacts, **ocr.parse_cache_args('epub')) == whole

    # What the extensionless run left behind: blocks recorded as an image source.
    stale = [dict(block, kind='ocr', page=1, artifact='image.png') for block in whole]
    ocr.atomic_json(checkpoint, dict(parser=ocr.PARSER, mode='text', kind='ocr', blocks=stale))
    assert ocr.parse_cached(artifacts, **ocr.parse_cache_args('epub')) is None, 'format changed'
    # And an empty result recorded beside a non-empty checkpoint is not this parse either.
    ocr.atomic_json(checkpoint, dict(parser=ocr.PARSER, mode='text', kind='epub', blocks=whole))
    assert ocr.parse_cached(artifacts, **ocr.parse_cache_args('epub')) == whole
    ocr.atomic_json(artifacts/'ocr-result.json', [])
    assert ocr.parse_cached(artifacts, **ocr.parse_cache_args('epub')) is None
    # A checkpoint written by another parser version invalidates the whole result.
    ocr.atomic_json(artifacts/'ocr-result.json', whole)
    ocr.atomic_json(checkpoint, dict(parser='docling:2.134.0:document:v2', mode='text',
                                     kind='epub', blocks=whole))
    assert ocr.parse_cached(artifacts, **ocr.parse_cache_args('epub')) is None

    # An image source writes no checkpoint, so an empty result stays the expected outcome.
    image = tmp_path/'image-artifacts'; image.mkdir()
    ocr.atomic_json(image/'ocr-result.json', [])
    assert ocr.parse_cached(image, **ocr.parse_cache_args('image')) == []
    # A damaged result is never trusted.
    (image/'ocr-result.json').write_text('{interrupted')
    assert ocr.parse_cached(image, **ocr.parse_cache_args('image')) is None


def test_cache_identity_is_derived_from_the_source_kind():
    """The worker holds a kind, not a file name, so each group's own extension is named."""
    assert ocr.parse_cache_args('pdf') == dict(mode='text', kind='ocr', whole_document=False,
                                               records_checkpoints=True, label=None)
    assert ocr.parse_cache_args('image') == dict(mode='text', kind='ocr', whole_document=False,
                                                 records_checkpoints=False, label='image.png')
    for kind, kind_name in (('epub', 'epub'), ('docx', 'docx')):
        assert ocr.parse_cache_args(kind) == dict(mode='text', kind=kind_name,
                                                  whole_document=True, records_checkpoints=True,
                                                  label='original')
    for kind in ('pptx', 'xlsx'):
        assert ocr.parse_cache_args(kind) == dict(mode='text', kind=kind, whole_document=False,
                                                  records_checkpoints=True, label='original')


def test_epub_parses_in_one_pass_without_a_page_range(tmp_path,monkeypatch):
    source=tmp_path/'book.epub';output=tmp_path/'artifacts'
    source.write_bytes(b'PK\x03\x04fake epub container')
    upstream=[]
    def create(mode,threads,suffix='.pdf',max_pages=None):
        upstream.append(('converter',suffix,max_pages))
        return SimpleNamespace(convert=convert)
    def convert(path,**kwargs):
        upstream.append(('convert',kwargs.get('page_range','absent'),kwargs.get('max_num_pages')))
        document=document_without_pages()
        document.pages={}
        document.export_to_dict=lambda: {}
        document.export_to_markdown=lambda: '# Atlas'
        return SimpleNamespace(status='success',document=document)
    monkeypatch.setitem(sys.modules,'docling.datamodel.base_models',
                        SimpleNamespace(ConversionStatus=SimpleNamespace(SUCCESS='success')))
    monkeypatch.setattr(ocr,'create_converter',create)
    monkeypatch.setattr(sys,'argv',['ocr',str(source),str(output)])
    ocr.main()
    # One whole-document pass labelled 'original', with no page range and no page bound.
    assert upstream==[('converter','.epub',None),('convert','absent',None)]
    blocks=json.loads((output/'ocr-result.json').read_text())
    assert [b['kind'] for b in blocks]==['epub']*3
    # The HTML-derived backend writes a placeholder page number; a citation must not claim it.
    assert [b['page'] for b in blocks]==[None]*3
    assert (output/'document.docling.json').exists() and (output/'document.docling.md').exists()
    progress=json.loads((output/'ocr-progress.json').read_text())
    assert (progress['completed'],progress['total'])==(1,1)
    checkpoint=json.loads((output/'ocr-pages/page-000001.json').read_text())
    assert checkpoint['kind']=='epub' and checkpoint['parser']==ocr.PARSER
    assert [b['page'] for b in checkpoint['blocks']]==[None]*3
    # The stored checkpoint is reusable, but never for another format.
    assert ocr.page_checkpoint(output/'ocr-pages/page-000001.json','text',None,'original','epub')
    assert ocr.page_checkpoint(output/'ocr-pages/page-000001.json','text',None,'original','docx') is None
    upstream.clear()
    ocr.main()
    assert upstream==[], 'A completed checkpoint must be reused instead of re-parsing'

    # A page-based format still asks for exactly one page at a time.
    deck=tmp_path/'deck.pptx';deck.write_bytes(b'PK\x03\x04fake deck')
    monkeypatch.setitem(sys.modules,'pptx',SimpleNamespace(Presentation=lambda path:SimpleNamespace(slides=[1,2])))
    monkeypatch.setattr(sys,'argv',['ocr',str(deck),str(tmp_path/'deck-out')])
    ocr.main()
    assert upstream==[('converter','.pptx',1000),('convert',(1,1),1000),('convert',(2,2),1000)]
    deck_blocks=json.loads((tmp_path/'deck-out/ocr-result.json').read_text())
    assert [b['page'] for b in deck_blocks]==[1,1,1,2,2,2]
    assert [b['kind'] for b in deck_blocks]==['pptx']*6


def test_pptx_pages_come_from_the_deck_and_are_bounded(tmp_path,monkeypatch):
    source=tmp_path/'deck.pptx';output=tmp_path/'artifacts'
    source.write_bytes(b'PK\x03\x04fake deck')
    monkeypatch.setitem(sys.modules,'pptx',SimpleNamespace(Presentation=lambda path:SimpleNamespace(
        slides=[1,2,3,4,5])))
    assert ocr.document_page_count(source,'.pptx',1000)==5
    assert ocr.document_page_count(source,'.pptx',2)==2
    pages=[]
    monkeypatch.setattr(ocr,'create_converter',lambda *args,**kwargs: object())
    def parse(converter,path,out,page,artifact,kind='ocr',max_pages=None):
        pages.append((page,artifact,kind,max_pages))
        document=document_without_pages()
        document.export_to_dict=lambda: {}
        document.export_to_markdown=lambda: '# Slide'
        return ocr.blocks_from_document(document,page,artifact,kind)
    monkeypatch.setattr(ocr,'parse_page',parse)
    monkeypatch.setenv('MAX_PDF_PAGES','2')
    monkeypatch.setattr(sys,'argv',['ocr',str(source),str(output)])
    ocr.main()
    assert pages==[(1,'original','pptx',2),(2,'original','pptx',2)]
    assert json.loads((output/'ocr-progress.json').read_text())['total']==2


def test_xlsx_pages_come_from_the_workbook(tmp_path,monkeypatch):
    class Workbook:
        sheetnames=['Jan','Feb']
        def close(self): self.closed=True
    workbook=Workbook()
    monkeypatch.setitem(sys.modules,'openpyxl',SimpleNamespace(load_workbook=lambda path,read_only:workbook))
    assert ocr.document_page_count(tmp_path/'book.xlsx','.xlsx',1000)==2
    assert workbook.closed, 'A read-only workbook keeps an open file handle until it is closed'



class _LayoutBox:
    def __init__(self, box):
        self.box = box

    def to_top_left_origin(self, height):
        assert height == 792
        return self

    def as_tuple(self):
        return self.box


def _layout_item(label, text, regions):
    return SimpleNamespace(
        label=SimpleNamespace(value=label), text=text,
        prov=[SimpleNamespace(page_no=1, bbox=_LayoutBox(box), charspan=span)
              for box, span in regions])


def test_adapter_keeps_furniture_splits_cross_row_merges_and_orders_rows():
    """Regression for a PDF CV: Docling's furniture layer held real content, and its item
    grouping attached one education row's date to the next row's institution.
    """
    asem = 'Advanced Semiconductor Academy of Malaysia, Cyberjaya, Selangor'
    uniten = 'Universiti Tenaga Nasional, Kajang, Selangor'
    april = 'April 2026 - May 2026'
    february = 'February 2020 - March 2024'
    pusat_left = 'Pusat Asasi Sains Universiti Malaya, Lingkungan Budi, Kuala Lumpur'
    pusat_right = 'June 2018 - June 2019'
    cross_row = uniten + ' ' + april
    pusat = pusat_left + ' ' + pusat_right
    items = [
        _layout_item('section_header', 'EDUCATION', [((36, 20, 100, 30), None)]),
        _layout_item('text', asem, [((36, 40, 343, 52), None)]),
        _layout_item('text', cross_row, [
            ((36, 70, 237, 82), (0, len(uniten))),
            ((468, 40, 569, 52), (len(uniten) + 1, len(cross_row)))]),
        _layout_item('text', february, [((432, 70, 561, 82), None)]),
        _layout_item('text', pusat, [
            ((36, 90, 341, 102), (0, len(pusat_left))),
            ((468, 90, 569, 102), (len(pusat_left) + 1, len(pusat)))]),
        _layout_item('page_footer', 'February 2016 - November 2017',
                     [((432, 110, 579, 122), None)]),
        _layout_item('text', 'Maktab Rendah Sains MARA Tun Ghafar Baba, Jasin, Melaka',
                     [((36, 110, 310, 122), None)]),
        _layout_item('page_footer', 'SPM | 5A+ 2A 1A- 1B+ | Major: Pure Science',
                     [((36, 125, 441, 137), None)]),
        _layout_item('page_footer', 'Page 3', [((500, 125, 560, 137), None)]),
    ]
    document = SimpleNamespace(
        pages={1: SimpleNamespace(size=SimpleNamespace(width=612, height=792))},
        iterate_items=lambda included_content_layers=None: iter((item, 0) for item in items))
    blocks = ocr.blocks_from_document(document, 1, 'page-1.png')
    assert [block['text'] for block in blocks] == [
        'EDUCATION',
        asem + ' ' + april,
        uniten + ' ' + february,
        pusat,
        'Maktab Rendah Sains MARA Tun Ghafar Baba, Jasin, Melaka February 2016 - November 2017',
        'SPM | 5A+ 2A 1A- 1B+ | Major: Pure Science',
    ]
    assert all(block['section'] == 'EDUCATION' for block in blocks[1:])
    assert blocks[-1]['block_type'] == 'page_footer'
