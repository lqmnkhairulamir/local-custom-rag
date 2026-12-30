# Parser-only migration: PaddleOCR → Docling

> **Superseded in part.** Tesseract was later removed entirely: a PDF is now read from its own
> text layer, and pages without one are transcribed by a local Ollama vision model. Everything
> below about Docling, the block/result schema, CPU-only PyTorch and checkpointing still holds;
> anything about Tesseract, OCR language packs or OCR engine settings does not.
> See [JEV_OCR_ROUTING.md](JEV_OCR_ROUTING.md).

## What changed

- Replaced the optional PaddleOCR/PaddlePaddle dependencies with **Docling 2.134.0** from the
  [Docling project](https://github.com/docling-project/docling).
- The isolated OCR subprocess now uses Docling's standard layout pipeline and its supported
  **Tesseract CLI** OCR engine, with installed `eng` and `msa` language packs.
- Uses **CPU-only PyTorch 2.8.0+cpu**, torchvision 0.23.0+cpu and four CPU threads by default.
  Runtime verification found `torch.version.cuda == None`, non-root UID 10001 and no PaddleOCR
  installation. No new LLM, embedding provider, cloud parser or GPU service was introduced.
- Preserved the OCR result schema (`text`, `page`, `section`, `kind`, `bbox`, `artifact`),
  progress-file schema, page checkpoints, cancellation/timeout supervision and page previews.
- Docling items are adapted in reading order; bounding boxes are converted to top-left
  coordinates. `OCR_PDF_MODE=structure` reconstructs tables into Markdown using fast TableFormer.
  The default `text` mode disables table reconstruction but retains Docling layout/OCR.
- Each conversion sees **one page image**, not an entire multi-page PDF. Docling's optional VLM,
  picture-description, classification, formula and code-enrichment features are disabled.
- New per-page Docling JSON/Markdown artifacts are retained. Checkpoints carry the parser
  version, OCR language and mode so old Paddle checkpoints cannot masquerade as Docling output.

## What did not change

Hash-based comparison against the pre-migration workspace confirmed the entire frontend,
frontend dependency manifests, API handlers, database, configuration, security guards and
citation-stream logic stayed unchanged. Only the OCR readiness field/import in the provider
module and OCR-specific failure wording in ingestion were adjusted; their remaining contents
matched their original hashes exactly.

All non-parser direct dependency versions were preserved, including FastAPI, Uvicorn,
LangChain/Ollama/Qdrant integrations, HTML parsing, Pillow and PyMuPDF. Gemma chat/vision,
embeddinggemma embeddings, LangChain retrieval/chunking, Qdrant and Jev code/configuration are
unchanged. Port **5757**, localhost-only binding, volume names and UID are unchanged.

**Necessary shared transitive dependency adjustment:** `websockets 17.2 → 16.1.1`.
[Docling 2.134.0](https://pypi.org/project/docling/2.134.0/) requires its standard SDK extra,
which declares `websockets>=14,<17`; unchanged LangSmith accepts `>=15`. 16.1.1 satisfies both.
No incompatible resolver overrides were used, and no other retained dependency version changed.

## Executed verification

- `uv run pytest -q`: **71 backend tests passed**, including parser adapter, CPU options,
  checkpoint identity, interrupted-page retry, partial-conversion rejection and existing
  ingestion/API/security/provider regressions.
- `npm test`: **15 frontend tests passed**, with no frontend changes.
- `docker compose build`: passed with frozen dependencies and CPU-only Torch wheels.
- Real Docker OCR acceptance: image, PDF and a two-page **image-only scanned PDF** all extracted
  English and Bahasa Melayu text with coordinates and correct original-page provenance.
  Native Docling JSON/Markdown artifacts and completed-page progress were verified.
  Output: [Docling OCR smoke log](artifacts/docling-ocr-smoke.log).
- Real structure-mode acceptance: reconstructed a three-row opening-hours table as Markdown;
  retry left checkpoint/native artifact modification times unchanged, proving page reuse.
  Output: [Docling structure smoke log](artifacts/docling-structure-smoke.log).
- Full local RAG integration acceptance passed after the replacement: Markdown, HTML, image,
  PDF and a public URL all became ready; real Docling extraction fed the unchanged Ollama
  embeddings/vision/chat and LangChain/in-memory Qdrant path. English and Bahasa Melayu
  answers were correct with five and two citations respectively. Jev was explicitly disabled
  and Qdrant was ephemeral in this test, so no authenticated cloud writes were made.
  Output: [Docling RAG pipeline smoke log](artifacts/docling-pipeline-smoke.log).
- Deployed container healthy at **http://localhost:5757**; frontend HTTP 200;
  `/api/status` reports OCR ready with the Docling/Tesseract detail.
- The pre-existing live source remained **ready** after deployment. No automatic reindex,
  source deletion, vector cleanup or authenticated cloud-write smoke was performed.

## Using the new parser

New uploads and fresh revisions use Docling. Already-parsed/indexed documents intentionally
retain their existing content/vectors. To replace a document's old extraction, choose
**Reindex** for that source; its new revision uses Docling, and the existing indexing/activation
logic remains unchanged. Completed legacy extraction caches are retained; unfinished old-parser
page checkpoints are rejected when Docling needs to extract a page.

Configuration (no need to copy over your existing `.env`):

```dotenv
OCR_PDF_MODE=text
OCR_CPU_THREADS=4
DOCLING_OCR_LANGUAGES=eng,msa
```

Use `OCR_PDF_MODE=structure` for table-heavy documents, then recreate the container and reindex
that source. Docling model weights use the existing cache volume under `/app/cache/docling`
and `/app/cache/huggingface`; Tesseract language packs ship in the image. Old Paddle caches were
left untouched to avoid destructive volume changes. First-use downloads can still hold the
model-loading stage briefly; parser replacement is not a promise of instant OCR or guaranteed
accuracy on handwriting/poor scans. Page-wise conversion does not reconstruct tables or heading
continuity spanning page boundaries.
