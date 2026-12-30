# Document parsing: text layer first, Jev-routed OCR model second

Tesseract is gone. A PDF is now read from **its own text layer**, and pages that have none —
scanned pages and uploaded images — are transcribed by a **local Ollama vision model**
(`deepseek-ocr-1` by default). When Jev routing is enabled, Jev judges each page's extracted text
and escalates pages it considers unusable to that same model.

Supersedes the parser section of [DOCLING_MIGRATION.md](DOCLING_MIGRATION.md).

## Why: the old route was corrupting good documents

The previous parser rendered every page to a PNG and ran Docling over the image with Tesseract, so
it never saw the PDF's text layer. Tesseract then won over a perfectly good text layer. Measured on
the ingested corpus:

| Finding | Measurement |
| --- | --- |
| Pages where a good text layer was replaced by worse OCR text | **19 pages across 4 sources** |
| Example, source `355d80a9` page 27 | Text layer: `"...hectic match. Just like leveling up abilities..."` — indexed text: `"44096 ujoyie auinbs1 30..."` (mirrored) |
| Genuinely scanned source | `cddafa76`, 48 pages, **0 pages with a text layer** |
| `deepseek-ocr-1` on the mirrored page | Correct prose in **2.2 s** |
| Gemma vision transcribing the same page | **34.4 s**, degenerated into repeating `+10%` |

## Routes

```
render page PNG (fitz 1.5x)  ─┬─► Docling, do_ocr=False, page_range=(n,n)   text layer
                              │      └─ text present ────────────► KEEP
                              │      └─ no text, no ink ────────► DROP (blank page)
                              │      └─ no text, has ink ───────► OCR model
                              └─► Jev usability score (optional)
                                     └─ score < JEV_OCR_MIN ────► OCR model
```

Escalated pages are transcribed with `POST /api/generate` on the local Ollama endpoint
(`prompt: 'Free OCR.'`, `num_ctx: 8192`, `num_predict: 2048`, temperature 0). The model's template is
a raw prompt passthrough, so it is called directly rather than through a chat interface. Results are
cached per page in `artifacts-<revision>/escalations.json`, keyed by model and prompt, so a retried
ingestion never pays twice.

## Blank pages are never sent to the model

A page with no text layer and no ink is empty. Asking a vision model about it produces invented
commentary — measured on a real blank page of the corpus:

| Prompt | Output on a 0%-ink page |
| --- | --- |
| `Free OCR.` | 417 chars: *"The image you've shared appears to be a blank white canvas, devoid of any text or discernible objects..."* |
| `<|grounding|>Convert the document to markdown.` | 2052 chars of `text[[0, 0, 997, 997]] # 1. 1. 1. 1. ...` |

Both would have been indexed as `kind='ocr'`, i.e. as document text. Pages below
`OCR_BLANK_PAGE_PERCENT` (default 0.1% dark pixels) are therefore dropped without any model call.
Measured: blank pages 0.0% ink, a text page 35.9%, a full-page image 98.0%.

## Configuration

```dotenv
OLLAMA_OCR_MODEL=deepseek-ocr-1
OLLAMA_OCR_TIMEOUT_SECONDS=120
OCR_BLANK_PAGE_PERCENT=0.1
JEV_OCR_ENABLED=false
JEV_OCR_MIN=0.5
JEV_OCR_MAX_PAGES=200
JEV_OCR_SAMPLE_CHARS=400
JEV_OCR_BATCH_PAGES=50
```

`JEV_OCR_ENABLED` governs **only the Jev judgment**. The route rule for pages with no text layer is
unconditional, so image uploads and scanned PDFs keep working with the flag off.

Jev never sees a page image: it scores a bounded text sample per page (default 400 characters),
batched into one listwise request per 50 pages, against a custom rubric asking whether the text is
coherent and usable or garbled. The rubric and its true/false criteria live in
`EXTRACTION_QUESTION` in [providers.py](backend/app/providers.py); it passes the library's own
`validate_instruction` check.

## Failure modes

| Situation | Behaviour |
| --- | --- |
| Ollama unreachable or returns an error | That page keeps its first-pass text; ingestion still succeeds |
| Model returns empty output | First-pass text is kept; the page is not replaced with nothing |
| Jev routing enabled without `TYPESAFE_API_KEY` | Ingestion fails cleanly and retries per worker backoff — never a silent unjudged parse |
| Jev returns a malformed response | `SafeError`, same as the chat rerank path |
| More flagged pages than `JEV_OCR_MAX_PAGES` | The rest keep their first-pass text and the stage reports the OCR progress |
| Blank page | Dropped, no model call |

## Verification

| Check | Result |
| --- | --- |
| Backend regression suite | **163 passed** |
| `ocr_smoke.py` in-container | PDF text layer extracted with coordinates; image and scanned PDF correctly report **no** local text |
| Route probe on `355d80a9` | 34 of 36 pages from the text layer, 2 pages (both blank, 0% ink) correctly excluded |
| Full pipeline on the real PDF, throwaway storage | 53.5 s; page 27 indexed text is now the **correct** text layer content; blank pages 2 and 35 dropped; 144 chunks from 34 pages |
| Scanned 48-page book (`cddafa76`), throwaway storage | 107.2 s; **48 of 48 pages** transcribed by `deepseek-ocr-1`, 48 chunks, median 183 chars, no pages dropped. Page 3: `"Assalaamu 'alaikum. My name is Iman and I am a Muslim from Palestine..."` |
| Live Jev calibration (`JEV_OCR_MIN`) | **Not run** — needs your credentials and consumes quota |
| Tesseract removed from the image | `which tesseract` → not present |

Logs: [build](artifacts/ocr-routing-build.log), [parser smoke](artifacts/ocr-smoke.log).

Calibrate `JEV_OCR_MIN` on your own corpus before enabling routing:

```bash
docker compose exec -T chatbot python - < scripts/ocr_route_probe.py <source-id> --jev
```

Add `--ollama` to also see what the OCR model produces for the pages it would receive.

## Privacy

- Page **images** go only to the local Ollama endpoint.
- With routing enabled, a bounded **text sample of every page** is sent to TypeSafe during
  ingestion — including pages of sources you may never query. That is a wider flow than chat-time
  reranking, which only ever sends retrieved passages.
- Routing is off by default for exactly that reason.

## Reindexing

Already-indexed sources keep their old text until reindexed. The parser identity is
`docling:2.134.0:document:v4` (it changed after the text-layer migration), so old page
checkpoints are discarded rather than reused.
Reindexing a source re-reads every page; note that `MAX_VISION_PAGES` also applies to the new
revision, so a large value re-describes every page with the vision model and makes the reindex
much slower.

## Rollback

Revert `backend/app/{config,ocr,ingestion,providers,main}.py`, the Dockerfile and the compose/env
entries, then rebuild and reindex. No vector or schema migration is involved.
