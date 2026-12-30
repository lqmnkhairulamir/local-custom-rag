# Local RAG

A self-hosted knowledge assistant for English and Bahasa Melayu. Upload documents, ask questions, and get answers with citations back to the original page or section.

Everything runs on your own machine: the language models, the vector database and document parsing. No cloud AI or vector-database account is needed.

- **Cited answers** from PDFs, scans, images, e-books, Office files, Markdown, HTML and single web pages
- **Several libraries at once**: one question can draw on, and cite, multiple knowledge libraries
- **Separate accounts**: each person sees only their own libraries and conversations
- **Relevance reranking** by a small local model, so weak matches are dropped before the answer is written
- **Resumable ingestion** with visible progress that survives a closed tab or a restart

## How it works

Docker Compose runs six services:

| Service | What it does |
| --- | --- |
| `chatbot` | React UI and FastAPI backend on port 5757; parses documents with [Docling](https://github.com/docling-project/docling) on the CPU |
| `postgres` | Postgres 17 with pgvector; stores text chunks and their vectors |
| `llama-chat` | llama.cpp serving Gemma 4 12B: answers, scanned-page OCR, image descriptions, conversation titles |
| `llama-embed` | llama.cpp serving EmbeddingGemma 2: turns text into vectors |
| `llama-decision` | llama.cpp serving D3-Mini: scores how relevant each passage is |
| `cloudflare` | Optional Cloudflare Tunnel for public access |

For each question, the app:

1. Finds the `TOP_K` closest passages across the selected libraries.
2. Has D3-Mini score them, and drops those below `DECISION_RELEVANCE_MIN`.
3. Sends the best `MAX_EVIDENCE` passages to Gemma, which streams an answer with `[S1]`-style citations.

If nothing relevant survives, the app says so instead of guessing.

Accounts, conversations, settings and job state are stored in SQLite. Original files are stored next to it in the `rag-data` volume.

## Quick start

### 1. Requirements

- Docker Engine or Docker Desktop with Compose
- An NVIDIA GPU with the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html). The three model services request a GPU.
- About 12 GB of disk space for the model files, plus room for the Docker images
- Internet access for the first build and the first PDF, when Docling downloads its layout models

### 2. Add the model files

Model weights are not in this repository. Put these GGUF files at exactly these paths:

```text
models/
├── Gemma4-12B-IT-QAT/
│   ├── gemma-4-12b-it-qat-q4_0.gguf           (7.0 GB)
│   └── mmproj-gemma-4-12b-it-qat-q4_0.gguf    (0.2 GB)
├── EmbeddingGemma-2/
│   └── embeddinggemma-2-Q8_0.gguf             (0.3 GB)
└── VLLM-D3-Mini/
    ├── vllm-d3-mini-Q4_K_M.gguf               (3.7 GB)
    └── mmproj-vllm-d3-mini-BF16.gguf          (0.7 GB)
```

To use different files, change the paths in [compose.yaml](compose.yaml).

### 3. Configure

```bash
cp .env.example .env
```

Edit `.env` before the first start:

- **`ADMIN_USERNAME` and `ADMIN_PASSWORD`**: the first administrator. Replace the example password; it is public.
- **`POSTGRES_PASSWORD`**: choose your own, and put the same user, password and database name in **`PGVECTOR_DSN`**. The two must match. URL-encode special characters in the DSN.

Never commit `.env`. It is ignored by Git and excluded from the Docker image.

### 4. Start

```bash
docker compose up --build -d postgres llama-chat llama-embed llama-decision chatbot
docker compose ps
curl http://localhost:5757/api/health
```

Open **http://localhost:5757** and sign in. API docs are at `/docs`.

This command leaves out the `cloudflare` service, which needs a tunnel token. `/api/health` only shows that the web app is up. Check **Settings & providers** in the UI, or `/api/status`, to see whether the models and database are ready.

## Using it

1. Create a knowledge library.
2. Upload files, or submit one public web page URL.
3. Wait for each source to show as ready.
4. Select one or more libraries and ask a question.
5. Open a citation to check the evidence behind an answer.

Conversations are named automatically from the first question. A name you type yourself is never overwritten.

### Supported sources

| Type | Formats | Notes |
| --- | --- | --- |
| PDF | `.pdf` | Uses the PDF's own text. Pages without text go to the OCR model. |
| Images | `.png` `.jpg` `.jpeg` `.webp` `.bmp` `.tif` `.tiff` | Transcribed and described by Gemma |
| E-books and Word | `.epub` `.docx` | Citations show the chapter or heading, because these formats have no page numbers |
| Slides and sheets | `.pptx` `.xlsx` | Citations keep the slide or sheet number |
| Text | `.md` `.markdown` `.txt` `.html` `.htm` | Must be UTF-8 |
| Web page | One public URL | Only that page is read. Content loaded later by JavaScript is not captured. |

Default limits per source are 100 MB, 1,000 PDF pages and 40 megapixels per image. You can upload up to 20 files at a time.

Images inside EPUB and Office files are not read. If the figures matter, convert the file to PDF first.

Generated image descriptions are labelled separately from the original text, because a model wrote them.

## Accounts

- People register with a username and password; no email is needed. Set `REGISTRATION_ENABLED=false` to close sign-up.
- The administrator can list accounts, issue temporary passwords and remove accounts. The account console does not show other people's documents or conversations.
- Five failed sign-ins lock an account for 15 minutes.
- Sessions last 14 days and renew while in use.
- `ADMIN_PASSWORD` only creates the first administrator. Changing it in `.env` later does **not** change the stored password; use **Settings & providers → Account**.
- Retrieval settings are shared by the whole server. Everyone can see them, but only an administrator can change them.

`SESSION_COOKIE_SECURE=true` suits HTTPS. If your browser will not stay signed in over plain `http://localhost`, set it to `false` for local use only.

## Configuration

Settings live in `.env`. Apply changes with `docker compose up -d` followed by the service names from the start command.

| Variable | Default | Purpose |
| --- | --- | --- |
| `TOP_K` | `12` | Passages retrieved per question (1–50) |
| `MAX_EVIDENCE` | `6` | Most passages sent to the answering model (1–40) |
| `JEV_ENABLED` | `true` | Turns D3-Mini reranking on or off. The name is left over from an earlier reranker. |
| `DECISION_RELEVANCE_MIN` | `0.2` | Lowest relevance score kept (0–1) |
| `COSINE_SCORE_MIN` | `0.2` | Lowest vector similarity kept |
| `CHAT_CONTEXT_TOKENS` | `16384` | Context window for the chat model |
| `CHAT_REASONING` | `false` | Asks the chat model to reason before answering. Compose also starts `llama-chat` with `--reasoning off`. |
| `OCR_PDF_MODE` | `text` | Use `structure` to rebuild tables in PDFs; slower |
| `MAX_VISION_PAGES` | `8` | PDF pages per source that get a generated description |
| `DECISION_OCR_ENABLED` | `false` | Lets D3-Mini send garbled PDF pages to OCR |
| `OCR_TIMEOUT_SECONDS` | `1800` | Time limit for parsing one source |
| `LLAMA_SLEEP_IDLE_SECONDS` | `180` | Idle time before a model service goes to sleep |
| `LLAMA_CHAT_GPU_LAYERS`, `LLAMA_EMBED_GPU_LAYERS`, `LLAMA_DECISION_GPU_LAYERS` | `99` | Layers kept on the GPU. Lower these if you run out of GPU memory. |
| `D3_MINI_CTX_SIZE` | `16384` | Context window for D3-Mini |

- `TOP_K`, `MAX_EVIDENCE` and reranking can also be changed in the UI by an administrator. **Values saved there override `.env`.**
- Older `.env` files may contain `JEV_RELEVANCE_MIN`, `JEV_TIMEOUT_SECONDS` or `JEV_MAX_RETRIES`. Compose ignores those; use the same names starting with `DECISION_`.
- Compose passes only the variables listed in [compose.yaml](compose.yaml). To use others that the backend supports, such as `ADMIN_PASSWORD_FILE`, add them there first.

### Changing the embedding model

Vectors from different models cannot be mixed. Set a new `PGVECTOR_COLLECTION` name along with the new model, then **Reindex** every source. Until you do, a source can still show as ready but will not appear in answers.

The same applies when upgrading from the older Qdrant version of this project: its vectors are not copied to Postgres, so every source needs a reindex.

## Improving answers

1. **Check the evidence first.** Open the citation or source preview. If the text is garbled or missing, the problem is in parsing, not in the answer.
2. **Reindex** after changing parsing settings. Existing sources do not update by themselves.
3. **Raise `TOP_K` to find more.** Raising `MAX_EVIDENCE` alone only helps when more passages pass the relevance filter.
4. **For scanned or illustrated PDFs**, raise `MAX_VISION_PAGES` and reindex.
5. **Lower `DECISION_RELEVANCE_MIN` last**, and only a little. It lets weaker evidence through.

Citations show where an answer came from. They do not guarantee that it is right.

## Privacy

- Documents, vectors, questions and answers stay on your machine, in Docker volumes.
- The app makes outbound requests to fetch web pages you submit and to download Docling's models.
- If you enable the Cloudflare Tunnel, traffic to your public hostname passes through Cloudflare.
- Anyone with Docker access on the host can read the stored data and the environment variables.

## Public access with Cloudflare Tunnel

1. Create a remotely managed tunnel in Cloudflare and point its public hostname to `http://chatbot:5757`.
2. In `.env`, set `TUNNEL_TOKEN` to the tunnel's token and `ALLOWED_HOSTS` to your hostname, for example `rag.example.com`.
3. Start all services:

   ```bash
   docker compose up --build -d
   ```

Before you share the address:

- Use strong administrator and database passwords.
- Set `REGISTRATION_ENABLED=false` unless you want strangers to create accounts and use your GPU.
- Consider adding a Cloudflare Access policy as a second gate.

The app's own port stays bound to `127.0.0.1`, so it is not exposed to your local network. Cloudflare limits upload size by plan; upload very large files through `http://localhost:5757`.

## Operations

```bash
docker compose logs --tail=100 chatbot         # app logs
docker compose logs --tail=100 llama-chat      # model logs
docker compose up --build -d chatbot           # deploy code changes
docker compose down                            # stop and keep all data
```

**Do not run `docker compose down -v`** unless you want to delete all documents, accounts and vectors.

### Back up

Back up both stores together, with the app stopped so that they match:

```bash
mkdir -p backups
docker compose stop chatbot
docker run --rm -v local-rag-5757_rag-data:/data:ro -v "$PWD/backups:/backup" \
  alpine:3.22 tar -czf /backup/rag-data.tar.gz -C /data .
docker compose exec -T postgres sh -c 'pg_dump -U "$POSTGRES_USER" -d "$POSTGRES_DB" -Fc' > backups/pgvector.dump
docker compose start chatbot
```

Keep backups private and out of Git: they contain your documents and conversations. When restoring, use both files from the same backup, keep the app stopped, and keep the files owned by UID/GID `10001`.

### Troubleshooting

| Problem | What to check |
| --- | --- |
| A model service keeps restarting | The model file is missing or misnamed, or the GPU is unavailable. See `docker compose logs llama-chat`. |
| Out of GPU memory | Close other GPU programs, or lower the `LLAMA_*_GPU_LAYERS` values. |
| PGVector shows as unavailable | `PGVECTOR_DSN` must match the `POSTGRES_*` values. Changing `POSTGRES_PASSWORD` after the first start does not change the password in the existing database; use `ALTER USER`. |
| "D3-Mini evaluation failed" | Check `llama-decision`, or turn off reranking in the settings. |
| "A passage is too long for D3-Mini" | All passages are scored in one request. Lower `TOP_K` or raise `D3_MINI_CTX_SIZE`. |
| "Embedding model changed" | See [Changing the embedding model](#changing-the-embedding-model). |
| The first PDF is slow | Docling is downloading its layout models. Later files use the cache. |
| Scanned pages have no text | Check that `llama-chat` is ready, then reindex the source. |
| "Insufficient evidence" too often | See [Improving answers](#improving-answers). |
| "Unapproved request host" | Add the hostname to `ALLOWED_HOSTS`. |
| Sign-in returns `423` | The account is locked. Wait 15 minutes. |
| `502` through the tunnel | The host may be overloaded. Indexing jobs keep running on the server; reload to see their state. |
| The UI looks old after an update | Rebuild with `--build`; a restart reuses the old image. |

## Development

Backend (Python 3.11 or 3.12, with [uv](https://docs.astral.sh/uv/)):

```bash
cd backend
uv sync --frozen --group dev     # add --extra ocr for real document parsing
uv run pytest
```

Frontend (Node.js 20.19+ or 22.12+):

```bash
cd frontend
npm ci
npm test
npm run build
npm run dev                      # proxies /api to localhost:5757
```

The tests use mocked models, so they need no GPU or credentials.

### Acceptance scripts

The scripts in `scripts/` check a real installation: Docker, the model servers and Postgres. They use synthetic content and clean up after themselves. Run them from the project folder, after rebuilding the image if the code has changed.

**In a private copy of the app.** These start a second, temporary copy of the app in its own container, with its own storage and its own Postgres table. Your data is not touched, but they share the GPU with the running app.

```bash
docker compose run --rm -T -v "$PWD/scripts:/scripts:ro" chatbot python /scripts/pipeline_smoke.py
```

| Script | Checks |
| --- | --- |
| `pipeline_smoke.py` | Markdown, HTML, image, PDF and web page ingestion, then cited answers |
| `cloud_live_smoke.py` | Answers with D3-Mini reranking, refusal without evidence, and vector deletion |
| `multikb_smoke.py` | One question across several libraries, including conflicting facts |
| `local_model_smoke.py` | Embeddings, PGVector and the chat model, without the web app |
| `url_extraction_smoke.py` | Text extraction from two real product pages; needs internet access |
| `jev_focused_smoke.py` | Reranking logic with mocked models; add `--no-deps` after `run` to skip Postgres |
| `ocr_smoke.py` | PDF text extraction, scanned-page detection and EPUB parsing |
| `docling_structure_smoke.py` | Table reconstruction and checkpoint reuse |

**Inside the running container.** `accounts_smoke.py` creates and removes one account. The others only read.

```bash
docker compose exec -T chatbot python - < scripts/cloud_check.py
docker compose exec -T chatbot python - "your question" < scripts/jev_pipeline_probe.py
```

| Script | Purpose |
| --- | --- |
| `cloud_check.py` | Quick check of the embedding server, D3-Mini and the vector table |
| `accounts_smoke.py` | Sign-in, isolation between accounts, and account removal |
| `jev_pipeline_probe.py` | Shows the passages, scores and draft answer for one question; helps when tuning `DECISION_RELEVANCE_MIN` |
| `ocr_route_probe.py` | Shows which pages of a PDF go to the OCR model; helps when tuning `DECISION_OCR_MIN` |

**On the host, against the running app.** These sign in as the administrator through `_session.py` and remove what they create. The browser scripts need [uv](https://docs.astral.sh/uv/) and Chromium.

```bash
python3 scripts/smoke.py
uv run --with playwright playwright install chromium     # once
uv run --with playwright python scripts/ui_smoke.py
```

| Script | Checks |
| --- | --- |
| `smoke.py` | Main API routes, provider status and cross-origin protection |
| `title_smoke.py` | Automatic conversation titles |
| `persistence_smoke.py` | Data survives recreating the app container. This interrupts the app, so run it when nobody is using it |
| `ui_smoke.py` | Main screens and both themes; saves screenshots to `artifacts/` |
| `jev_ui_smoke.py` | Settings panel, privacy notice and mobile layout |
| `multikb_ui_smoke.py` | One question across two libraries, in the browser |
| `rename_ui_smoke.py` | Renaming a conversation |

`backfill_titles.py` is a maintenance tool that names old conversations. Stop the app before using it; the steps are at the top of the file. Script names containing `cloud` or `jev` are left over from earlier versions; everything now runs locally.

## Project layout

```text
backend/     FastAPI app, ingestion worker and tests
frontend/    React + TypeScript UI
scripts/     Acceptance and maintenance scripts
models/      Model weights (not in Git)
```

[API_CONTRACT.md](API_CONTRACT.md) describes the HTTP API.

These documents are historical. They record earlier versions that used Ollama, Qdrant Cloud and TypeSafe: [VERIFICATION.md](VERIFICATION.md), [DOCLING_MIGRATION.md](DOCLING_MIGRATION.md), [EMBEDDING_MODEL_MIGRATION.md](EMBEDDING_MODEL_MIGRATION.md), [JEV_OCR_ROUTING.md](JEV_OCR_ROUTING.md) and [JEV_RERANKER_MIGRATION.md](JEV_RERANKER_MIGRATION.md).

## Limitations

- Runs as one app process with one ingestion worker. GPU work is queued, so users share its speed.
- No per-user quotas and no website crawling.
- OCR of handwriting, poor scans and complex layouts can be wrong. Check important facts against the original.
- Uploaded documents are treated as untrusted, but no filter fully protects against malicious content.
