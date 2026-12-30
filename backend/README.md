# Backend

FastAPI app with one background ingestion worker. It serves the API and the built frontend on port 5757.

For setup with Docker, see the [main README](../README.md). For request and response formats, see [API_CONTRACT.md](../API_CONTRACT.md).

## Develop and test

Requires Python 3.11 or 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --frozen --group dev     # add --extra ocr for real document parsing
uv run pytest
```

Tests use mocked models, so they need no GPU, database server or credentials.

The container starts the app like this:

```bash
uvicorn app.main:app --host 0.0.0.0 --port 5757 --workers 1
```

Keep it at one worker. Job handling, chat locks and GPU scheduling live inside the process.

To run it outside Docker, set `PGVECTOR_DSN` and the three `LLAMA_*_URL` variables to addresses you can reach. Compose does not publish ports for Postgres or the model servers.

## Modules

| File | Responsibility |
| --- | --- |
| `app/main.py` | Routes, access checks, upload validation, startup |
| `app/auth.py` | Passwords, sessions, first administrator |
| `app/db.py` | SQLite schema and queries |
| `app/ingestion.py` | Worker: parse, route pages, chunk, embed, clean up |
| `app/ocr.py` | Docling parser, run as a separate process |
| `app/providers.py` | llama.cpp clients, pgvector storage and search, reranking |
| `app/answering.py` | Retrieval, prompt and streamed answer |
| `app/citations.py` | Replaces citation markers that match no evidence |
| `app/titling.py` | Conversation titles |
| `app/security.py` | Safe file names and public-only URL fetching |
| `app/config.py` | Environment settings and their validation |

## Configuration

Common settings are in the [main README](../README.md#configuration). These matter mostly to developers:

| Variable | Default | Purpose |
| --- | --- | --- |
| `STORAGE_DIR` | `./data` | SQLite database, originals and parsed output |
| `FRONTEND_DIST` | `/app/frontend/dist` | Built frontend to serve |
| `LLAMA_CHAT_URL` | `http://llama-chat:8080` | Answers, OCR, image descriptions and titles |
| `LLAMA_EMBED_URL` | `http://llama-embed:8080` | Embeddings |
| `LLAMA_DECISION_URL` | `http://llama-decision:8080` | D3-Mini scoring, through `/v1/systemone` |
| `CHAT_MODEL`, `EMBEDDING_MODEL`, `DECISION_MODEL`, `OCR_MODEL` | see `app/config.py` | Model names. They should match the `--alias` values in `compose.yaml`. |
| `PGVECTOR_DSN` | empty | Postgres connection. Required for ingestion and retrieval. |
| `PGVECTOR_COLLECTION` | `local_rag_embeddinggemma2_v1` | Table that holds the vectors |
| `DECISION_TIMEOUT_SECONDS` | `120` | Time limit for each D3-Mini request |
| `DECISION_MAX_RETRIES` | `2` | Extra attempts after a failed D3-Mini request |
| `OCR_PAGE_TIMEOUT_SECONDS` | `120` | Time limit for transcribing one page |
| `VISION_DESCRIPTION_MIN_CHARS` | `200` | PDF pages with at least this much text get no generated description |
| `OCR_CACHE_DIR`, `DOCLING_CACHE_DIR`, `HF_HOME` | under `./cache` | Docling model downloads |

Some names still start with `jev`, such as `JEV_ENABLED`, the `jev_enabled` API field and `jev_thresholds`. They now control D3-Mini.

## Ingestion

1. **Parse.** Docling reads the document's own text on the CPU, in a separate process that can be cancelled. It does no OCR.
2. **Route pages** (PDFs and images only). Pages with no text go to the OCR model, and blank pages are dropped. If `DECISION_OCR_ENABLED=true`, D3-Mini also flags pages with garbled text. If OCR fails, the page keeps its original text.
3. **Describe.** Images and PDF pages with little text get a generated description, up to `MAX_VISION_PAGES`.
4. **Chunk.** Text is split into pieces of up to 1,200 characters with 150 characters of overlap. Very short or mostly non-letter fragments from PDFs and images are dropped.
5. **Embed and store.** Chunks are embedded in batches of eight and written to pgvector.

HTML pages are read by headings, paragraphs, lists and tables. If that captures less than half of the visible text on a longer page, all of the visible text is used instead.

### Reliability

- Parsed pages and vector batches are saved as they finish, so a retry continues from there.
- A failed job is tried up to three times before it is marked as an error.
- A reindex builds a new revision. The old one keeps answering questions until the new one is complete.
- Deleted sources disappear from answers at once. Their files and vectors are removed in the background, with retries.
- Uploading the same file twice to one library returns the existing source. The same applies to URLs.

## Answering

1. Embed the question together with the last two user questions.
2. Fetch the `TOP_K` nearest chunks, limited to the user's own selected sources and their active revisions.
3. Drop chunks below `COSINE_SCORE_MIN`.
4. Score the rest with D3-Mini in a single request, drop those below `DECISION_RELEVANCE_MIN`, and sort by relevance. A failed rerank returns an error; it is never skipped silently.
5. Stream the answer from up to `MAX_EVIDENCE` chunks and at most two page images.

One GPU task runs at a time. Waiting chat requests go ahead of ingestion work, but a task that has already started is not interrupted.

## Security

- All `/api` routes need a session except `/health`, `/status`, and `/auth/login`, `/auth/register` and `/auth/me`.
- Another user's data returns `404`, the same as data that does not exist.
- Requests must use an allowed host name, and cross-origin writes are rejected.
- URL imports only reach public addresses on ports 80 and 443. Every redirect is checked, and the resolved address is pinned.
- Uploads are checked against their file type before they are queued. Uploaded HTML is offered as a download, never rendered.
- `PATCH /api/settings` changes settings for the whole server, so it returns `403` unless the user is an administrator. Every signed-in user can read them.

## Limitations

- One process and one ingestion worker.
- Text from the OCR model has no position data, so it cannot be tied to an exact spot on the page.
- Tables and headings that continue across PDF pages are not joined.
- Citations point to real evidence, but nothing checks that each sentence of the answer is supported by it.
