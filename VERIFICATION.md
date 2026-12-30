# Verification report

> Historical initial-build verification (PaddleOCR). The active parser has since been replaced
> twice: first with Docling; then with a PDF text-layer pass plus a locally routed Ollama OCR
> model, which also removed Tesseract. See [DOCLING_MIGRATION.md](DOCLING_MIGRATION.md) for the
> parser lineage and [JEV_OCR_ROUTING.md](JEV_OCR_ROUTING.md) for the current parser, its
> measurements and the Jev page-routing layer. Earlier cloud tests below were not repeated or
> relabeled as Docling tests. Jev has also since moved to the `jev-reranker` library with
> relevance reranking as its only role; see [JEV_RERANKER_MIGRATION.md](JEV_RERANKER_MIGRATION.md).
> Earlier four-gate, buffered answer-checking and Tesseract OCR results below are historical, not
> live validation of the current integration.
>
> The embedding model has also changed: the active model is now **`embeddinggemma-2:740m`** writing
> to the dedicated `local_rag_embeddinggemma2_740m_v1` collection, replacing `bge-m3:567m` and
> `local_rag_bge_m3_v1`. The 768-dim `embeddinggemma:latest` and `local_rag_embeddinggemma_v1`
> results below are historical too. See [EMBEDDING_MODEL_MIGRATION.md](EMBEDDING_MODEL_MIGRATION.md)
> for measurements, the mandatory reindex step and the rollback caveats.

## Accounts (per-user isolation and the administrator)

Executed against this workspace on the **running** deployment. The live database held 6 knowledge
libraries, 41 source rows (1 ready), 24 conversations and 78 messages when the change was
deployed; a copy was taken first at `artifacts/accounts-migration/rag.sqlite3.pre-accounts`.

| Check | Observed |
| --- | --- |
| Anonymous `GET /api/knowledge-bases` / `/api/conversations` | **401** |
| Anonymous `GET /api/health` / `/api/status`, `GET /` (SPA shell) | **200** |
| `POST /api/auth/login` with `ADMIN_USERNAME`/`ADMIN_PASSWORD` from `.env` | **200**, HttpOnly session cookie; the password appears in no tracked file |
| Administrator's libraries and conversations after the one-time migration | **6 libraries, 24 conversations** — the pre-accounts data was adopted, not lost |
| `schema_migrations` after start-up | `1,2,3,4` — the adoption is recorded and does not run again |
| Registration of a throwaway account, then its workspace | **201**, empty library list and conversation list |
| That account reading the administrator's `kb_id` / `conversation_id` / `chat` / `/api/admin/users` | **404, 404, 404, 404** — identical to a nonexistent identifier |
| Administrator roster `GET /api/admin/users` | 2 accounts with `kb_count`/`source_count`/`conversation_count`; no hashes or tokens |
| `DELETE /api/admin/users/{id}` | **202** `{ok:true,sources_pending_cleanup:0}`; the removed account's own cookie then answered **401** |
| Administrator removing their own account | **400** `You cannot remove your own account.` |
| `GET /api/admin/overview` | `legacy_sources: 1` — the pre-accounts ready source needs one reindex before its vectors match the new owner filter |
| Public hostname over the Cloudflare Tunnel | shell **200**, anonymous API **401**, sign-in **200**, 6 libraries listed for the administrator |
| Backend suite | **224 passed** (179 before this change); `tests/test_auth.py` adds 45 account, isolation, administration and migration cases |
| Frontend suite + production build | **36 passed** (26 before), `tsc -b` clean, `vite build` produced the bundle |
| Credentials in the repository | `.env` only (gitignored, excluded from the image); `compose.yaml` passes `${ADMIN_USERNAME}`/`${ADMIN_PASSWORD}` through without values |
| `scripts/accounts_smoke.py` against the live container | **16/16 checks passed** — including the administrator's identifiers answering 404 to another account and the removed account's cookie answering 401 |
| `scripts/title_smoke.py` with a minted session | **PASS** — `status, token, title, complete`, a manual rename never overwritten; proves the authenticated chat stream still answers end to end |
| `scripts/smoke.py` with a minted session | **PASS** — OpenAPI, provider readiness, CRUD, 404s, hostile-origin rejection unchanged |
| Database after the acceptance runs | 6 libraries, 24 conversations, 78 messages, 1 account; every session row the checks created was deleted afterwards |

Rollback: restore `artifacts/accounts-migration/rag.sqlite3.pre-accounts` into the `rag-data`
volume and redeploy the previous image. The adoption step (`UPDATE ... WHERE user_id IS NULL`) is
the only irreversible part of this change.

## Current embedding model (`embeddinggemma-2:740m`)

Executed against this workspace on the running stack; only synthetic or already-owned content was
used.

| Check | Observed |
| --- | --- |
| Ollama `/api/embed`, single and batched input | **768 dimensions**, L2-normalized (norm 1.0) |
| `/api/tags` declared `embedding_length` for the same tag | **512** — metadata only; the app stores the measured 768 |
| Same model through LangChain `OllamaEmbeddings` (both `/api/embed` and the legacy `/api/embeddings` endpoint) | 768 dims, matching passage ranked first |
| Task-prefix comparison (`task: search result \| query: …`, `title: none \| text: …`) | Ranking unchanged, matching score slightly lower — prefixes not used |
| Backend suite | **179 passed** (177 before this change) |
| `ensure_store` guard | New tests: a missing collection is created at the measured width with cosine distance and payload indexes; a 1024-wide collection raises `incompatible embedding dimensions` |
| Rebuilt stack (`docker compose up --build -d`) | Healthy; `/api/settings` reports `embedding_model: embeddinggemma-2:740m`; `/api/status` reports `ollama.ready` |
| `local_rag_embeddinggemma2_740m_v1` | Created on first embedding: size **768**, `Cosine`, payload indexes, **1858 points** |
| `local_rag_bge_m3_v1` (kept for rollback) | Unchanged: size **1024**, **1858 points** |
| Reindex of the 6 existing sources | 6/6 `ready`; 1858 chunks re-embedded in ≈21 minutes |
| Live retrieval, three libraries (one Malay question) | Jev reranked 50 candidates per question; answers cited real passage text, including OCR text and generated visual descriptions |
| `scripts/local_model_smoke.py` | **PASS** — `EMBEDDING_MODEL embeddinggemma-2:740m DIMENSIONS 768`, bilingual cited answers |
| `scripts/pipeline_smoke.py` | **PASS** — Markdown, HTML, image, PDF and URL all `ready`, English answer with 5 citations, Malay answer with 2 |

Logs: [reindex progress](artifacts/embedding-migration-reindex.log),
[live retrieval](artifacts/embedding-migration-retrieval.log),
[local model smoke](artifacts/embedding-migration-local-model.log),
[pipeline smoke](artifacts/embedding-migration-pipeline.log).

**Two pre-existing environment interactions surfaced here; neither is caused by the embedding
change.** `scripts/pipeline_smoke.py` builds a credential-free app (`typesafe_key=''`, in-memory
Qdrant) but inherits the container environment, so it needs two values neutralised to express that
intent on a deployment whose `.env` enables Jev page routing:

```bash
docker compose exec -T -e ALLOWED_HOSTS= -e JEV_OCR_ENABLED=false -e JEV_ENABLED=false \
  chatbot python - < scripts/pipeline_smoke.py
```

- `ALLOWED_HOSTS` must be empty for the guard to fall back to its default host set, which includes
  the TestClient's `testserver` host; compose sets `localhost,127.0.0.1,::1`, so the script would
  otherwise fail its first request with `403 Unapproved request host.`
- `JEV_OCR_ENABLED=true` (this `.env`) makes PDF page routing call TypeSafe, which a keyless smoke
  cannot do; the PDF fixture then fails with `Jev is enabled; configure TYPESAFE_API_KEY…`. The
  script and the app are each behaving as written; passing the flags through the command is enough.

Reindex and retrieval can be reproduced with the app's own endpoints: `POST /api/sources/{id}/reindex`
for each source, then ask a question per library and check the citations in the answer.


Everything below was executed against this workspace. Commands, observed results, and the
distinction between credential-free, live-local, and live-cloud checks are recorded here so
you can reproduce or re-run them.

## Summary

| Area | Status | Evidence |
| --- | --- | --- |
| Docker build + start on port 5757 | ✅ Verified | `docker compose up --build -d`, container healthy, `127.0.0.1:5757` |
| Backend automated tests | ✅ 224 passed | `uv run pytest -q` |
| Frontend tests + production build + audit | ✅ 36 passed, 0 vulnerabilities | `npm test`, `npm run build`, `npm audit` |
| Accounts: sign-in, per-account isolation, administrator removal | ✅ Verified live | `## Accounts` below |
| HTTP acceptance (credential-free) | ✅ Passed | `scripts/smoke.py` |
| Real CPU PaddleOCR (image + PDF) | ✅ Passed | `scripts/ocr_smoke.py` |
| Local Ollama embeddings (768-dim) + bilingual cited chat | ✅ Passed | `scripts/local_model_smoke.py` |
| Full ingest→retrieve→cite pipeline, all input types | ✅ Passed | `scripts/pipeline_smoke.py` |
| Browser UI, both themes, responsive | ✅ Passed | `scripts/ui_smoke.py` |
| Data persistence across container recreation | ✅ Passed | `scripts/persistence_smoke.py` |
| **Qdrant Cloud write/read + cleanup** | ✅ Verified live | `scripts/cloud_live_smoke.py` |
| **TypeSafe Jev live schema** | ✅ Verified live | `scripts/cloud_check.py` |

## Docker and deployment

- Multi-stage build: Node builds the React/Vite frontend, Python 3.12 runtime serves the API
  and static assets. One port, **5757**, published as `127.0.0.1:5757:5757`.
- Container runs as non-root **UID 10001**; `/app/data` and `/app/cache` are writable
  (`storage_writable: True`, `cache_writable: True`).
- `docker compose ps` reported `Up ... (healthy)`; `GET /api/health` returned `{"status":"ok"}`.
- OCR model weights are cached in the `local-rag-5757_ocr-cache` volume; 14 model directories
  were present after the OCR runs, so first-use download happens once.
- Persistence check recreated the container with `--force-recreate` (volumes retained). The
  knowledge base, the two-message bilingual conversation, and a changed `max_evidence` setting
  all survived. Named volumes were never removed.

## Automated tests

- Backend: **224 passed** (`uv run pytest -q`), covering SSRF/DNS controls, host and origin
  rejection, filename/media validation, chunk provenance, Jev routing and failure modes,
  citation stream validation (including grouped markers), retrieval gating, deduplication,
  restart/retry durability, local and cloud cleanup, the chat SSE contract, and (in
  `tests/test_auth.py`) registration, password policy and hashing, sign-in lockout, session
  forging/expiry/revocation, cross-account isolation of every route, administrator listing,
  password reset and removal, the pre-accounts adoption, and the owner filter reaching retrieval.
- Frontend: **36 passed** (`vitest`), including the system-dark theme-toggle regression and the
  sign-in, sign-up, session-expiry, forced-password-change, sign-out and administrator cases.
  `npm ci` from the lockfile, `tsc -b && vite build`, and `npm audit` (0 vulnerabilities).

## Live local verification

**PaddleOCR (CPU)** — a generated image and PDF were parsed through the real
`PaddleOCR`/`PPStructureV3` pipelines. Both extracted the expected English **and** Bahasa
Melayu text and returned bounding boxes:

```
image.png    -> "Atlas library opens at nine." / "Perpustakaan Atlas ditutup pada hari Ahad."  (coordinates: yes)
document.pdf -> "Atlas document parsing test" / "English and Bahasa Melayu knowledge sources." (coordinates: yes)
```

**Local models** — `embeddinggemma:latest` returned **768-dimensional** vectors for English and
Malay input. A LangChain + in-memory Qdrant round trip produced grounded, cited answers in both
languages (`...opens at 9:00 AM on weekdays [S1]` / `...ditutup pada hari Ahad [S2]`).

**Full pipeline** — Markdown, HTML, PNG, PDF and a public URL (`https://example.com/`) were all
ingested to `status: ready`. Text-only sources produced no generated descriptions; image and PDF
sources produced OCR blocks **plus** labeled `visual_description` blocks. Embedded HTML `<script>`
content was stripped. A duplicate upload returned the original source id. Final answers:

| Question | Answer | Citations |
| --- | --- | --- |
| English | `The Atlas library opens at 9 AM on weekdays [S1, S2, S3, S4, S6].` | 5 |
| Bahasa Melayu | `Tidak, Perpustakaan Atlas ditutup pada hari Ahad [S1][S2].` | 2 |

**Browser UI** — real Chromium at 1440×1000 and 390×844, no console errors. Dark mode background
resolved to `rgb(0, 0, 0)` and light mode to `rgb(255, 254, 247)`, matching the requested pure
black / cream white palette. Mobile viewport had no horizontal overflow. Screenshots:
[desktop dark](artifacts/desktop-dark.png), [desktop light](artifacts/desktop-light.png),
[mobile light](artifacts/mobile-light.png).

## Live cloud verification

Run against your configured Qdrant Cloud endpoint and TypeSafe account, with synthetic content
only. Full output: [artifacts/cloud-live.log](artifacts/cloud-live.log).

**Jev (`jev-latest`)** — historical: one evaluation request returned HTTP 200 with the documented schema:
top-level `answers`/`model`/`usage`, all four questions typed `noul`, probabilities
`is_relevant 0.98`, `contains_answer_evidence 0.99`, `contradicts_query_premise 0.05`,
`contains_prompt_injection 0.06`, and usage of 389 input / 85 output tokens. That four-question
routing has been removed; the current integration sends one listwise relevance request through
`jev-reranker` and consumes only its per-document `results`. This also confirms the documented
reality that **Jev evaluates passages and does not produce embeddings**.

**Qdrant Cloud (`local_rag_embeddinggemma_v1`)** — the dedicated collection was created on first
embedding and the full path was exercised: upload → OCR/text parse → embed → upsert → filtered
retrieval → Jev gate → answer → delete.

| Stage | Observed |
| --- | --- |
| Points before | 0 |
| After ingest | 1 |
| English answer | `The Atlas Reading Room opens at 9:00 AM on weekdays [S1].` → `atlas-operating-hours.md` |
| Bahasa Melayu answer | `Bilik Bacaan Atlas dibuka pada pukul 9:00 pagi pada hari bekerja dan ditutup pada pukul 6:00 petang [S1].` |
| Unsupported question | `I do not have sufficient relevant evidence in the selected sources to answer this question.` with **zero** citations (no fabrication) |
| After deleting the source | **0** points — physical cloud cleanup confirmed |
| Residual test vectors | 0 |

## Defect found and fixed during verification

The first full pipeline run answered correctly but persisted **zero citations**. Cause: the model
grouped markers as `[S1, S2, S3]`, while both the streaming validator and the post-generation
filter only understood single `[S1]` markers. This also meant a grouped *invented* marker such as
`[S4, S99]` could have reached the reader unreviewed. Both paths now parse and validate every id
inside a bracket group, a group containing any unknown id is replaced with
`[unverified citation]`, and regression tests cover single, grouped, split-across-tokens,
duplicate, markdown-link and stray-id cases.

## Known limitations (not defects, but real)

- **Vision scope**: PDF visual description uses full-page previews for the first
  `MAX_VISION_PAGES` pages (default 8) — not per-figure crop segmentation. OCR still covers
  every page. The live cloud run used `MAX_VISION_PAGES=1` for speed.
- **Tables**: layout blocks, page, section and bounding boxes are retained, but repeated
  table-header reconstruction and coordinate highlighting are not implemented.
- **Context handling**: bounded recent-turn history is included in retrieval and generation; there
  is no separate LLM query rewrite or vector-based long-term memory.
- **Dedup**: exact SHA256 per knowledge base/kind for uploads and normalized-URL dedup for links.
  No semantic/fuzzy dedup, and URLs are never automatically re-crawled.
- **Scale**: one worker, one process, no distributed queue or leases. Storage, CPU OCR time,
  Ollama memory, Qdrant plan capacity and API quotas remain the real limits — there is no
  promise of unlimited documents.
- **Security**: personal localhost deployment with no authentication. Host allowlist,
  same-origin write checks, SSRF guards, sanitized rendering and citation validation are
  mitigations, not a substitute for authentication if you ever expose this beyond localhost.
- **Jev**: one listwise request scores the whole candidate set, so request count no longer grows
  linearly with the candidate count; splitting and retries happen inside `jev-reranker`. The
  relevance floor is a starting heuristic, not a calibrated accuracy guarantee, and Jev cannot
  detect an unsupported claim in the generated reply.

## Outstanding recommendation

`.env` currently contains the **same** Qdrant and TypeSafe keys that were disclosed in chat
(verified by fingerprint comparison; neither value was printed or written into project files).
Rotate both at the provider, then update `.env` and restart:

```bash
docker compose up -d --force-recreate
```

Project files, images, tests and logs contain no credentials — only `.env` (git-ignored and
Docker-ignored) holds them. Rotating is still worthwhile because the earlier values were shared
in a chat transcript.
