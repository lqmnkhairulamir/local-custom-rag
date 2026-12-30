# Embedding model: `bge-m3:567m` → `embeddinggemma-2:740m`

Both models run on the same local Ollama endpoint. This change swaps which one produces every
document and query vector, moves the vectors into a new dedicated Qdrant collection, and reindexes
the existing sources into it. The old collection is left in place.

## What changed

| | Before | After |
| --- | --- | --- |
| `EMBEDDING_MODEL` | `bge-m3:567m` | `embeddinggemma-2:740m` |
| Vector width | 1024 | 768 (measured, normalized) |
| `QDRANT_COLLECTION` | `local_rag_bge_m3_v1` | `local_rag_embeddinggemma2_740m_v1` |
| Retrieval path | unchanged — same LangChain `OllamaEmbeddings`, same scheduler, same filters | unchanged |
| Jev relevance reranking | unchanged | unchanged |

There is no code change to the embedding path. `embeddinggemma-2:740m` is served through the same
`OllamaEmbeddings` client and the same `/api/embed` call, so the migration is configuration plus
data, not new machinery.

## Measured behavior

Everything below was measured against the local Ollama runtime in this workspace, not taken from
model documentation.

- **Dimensions.** `/api/embed` returns **768** values for single and batched input; the returned
  vectors are L2-normalized (norm ≈ 1.0). Ollama's own `/api/tags` entry for this tag declares
  `embedding_length: 512`, which does not match what the model actually returns. The application
  stores and validates the **measured** width (768) — `ensure_store()` sizes the collection from the
  first real embedding, so a declaration is never trusted.
- **Retrieval ranking.** With a bilingual probe set (EN/Malay question, a matching passage, a
  same-topic distracter and an unrelated passage), the new model ranks the matching passage first:
  the English question scored `0.967` against its passage versus `0.814` and `0.592`; the Malay
  question scored `0.955` versus `0.853` and `0.581`. The same probe with bge-m3 produced
  `0.906/0.778/0.332` and `0.823/0.843/0.295`.
- **Task prefixes are unnecessary here.** EmbeddingGemma-family models are published with
  task prefixes (`task: search result | query: …`, `title: none | text: …`). Prefixing the probe
  left the ranking unchanged and *lowered* the matching passage's score (`0.954` and `0.922`
  instead of `0.967` and `0.955`), and `langchain_ollama` 1.1.0 exposes no query/document prompt
  hook (`embed_query(t)` is `embed_documents([t])[0]`). Plain text is used with no wrapper class.
- **Cosine range shift.** Unrelated text scores far higher than it did with bge-m3 (≈0.58 vs
  ≈0.33), so `COSINE_SCORE_MIN=0.2` is now a weak sanity guard rather than a filter. Jev's
  `JEV_RELEVANCE_MIN` remains the actual evidence gate; the floor was deliberately **not**
  retuned.

## Environment changes

```dotenv
EMBEDDING_MODEL=embeddinggemma-2:740m
QDRANT_COLLECTION=local_rag_embeddinggemma2_740m_v1
```

- `COSINE_SCORE_MIN`, `JEV_RELEVANCE_MIN`, `TOP_K`, `MAX_EVIDENCE`, `CHAT_CONTEXT_TOKENS` are
  unchanged. The default embedding width is not a configurable value: it is measured.
- The Ollama tag is matched **exactly** by the readiness check, so `ollama list` must show
  `embeddinggemma-2:740m`; `bge-m3:567m` no longer needs to be installed (keep it while the old
  collection is your rollback path).
- `compose.yaml`, `.env` and `.env.example` carry the same pair. `.env` is git-ignored, so a fresh
  clone takes the tracked defaults from `backend/app/config.py` and `compose.yaml`.

## Why the collection name must change with the model

`QDRANT_COLLECTION` is a vector space, not a cache. Two models can emit the same width and still be
incompatible, so the name encodes the model rather than the number:

- `ensure_store()` refuses to use an existing collection whose size or distance disagrees with the
  first measured embedding, so a 1024-wide bge-m3 collection cannot silently accept 768-wide
  vectors.
- A per-collection row in the local SQLite `settings` table (`embedding_manifest:<collection>`)
  records which model wrote it; ingestion and chat refuse to mix a collection with a different one.
- The older `local_rag_embeddinggemma_v1` name is deliberately **not** reused: its manifest row is
  pinned to `embeddinggemma:latest`, a different 768-dimensional model, so reusing that name would
  make ingestion and chat fail closed until the row was deleted.

## Files that changed

- `backend/app/config.py` — the two defaults (`EMBEDDING_MODEL`, `QDRANT_COLLECTION`).
- `compose.yaml`, `.env`, `.env.example` — the same pair of values.
- `backend/tests/test_provider_contract.py` — two tests for `ensure_store`: a missing collection is
  created at the measured width with cosine distance and the metadata payload indexes, and a
  collection built for another model (1024) is rejected with a safe error. This guard was previously
  untested, and it is the one that turns a half-applied change into a clear failure.
- `scripts/local_model_smoke.py` — comment only.
- `README.md`, `backend/README.md`, this document, `VERIFICATION.md`.

**Unchanged:** the embedding/retrieval code path, chunking, ingestion and its revision/checkpoint
model, the SQLite schema (no migration), chat/SSE, Jev, OCR/Docling, the REST contract, the
frontend, Compose services/networks/volumes, and the Dockerfile.

## Reindexing existing sources

Swapping the model and collection does **not** move existing vectors. A source that is not reindexed
keeps its `status: ready` and chunk count while contributing nothing to retrieval, because its
vectors live in the old collection. The supported path is the existing per-source **Reindex**
action (`POST /api/sources/{id}/reindex`), which bumps the revision, re-extracts, re-embeds into the
new collection and queues the previous revision for cleanup.

Two consequences worth knowing:

- Cleanup deletes only from the **active** collection, so the old bge-m3 vectors are orphaned rather
  than removed. Delete `local_rag_bge_m3_v1` yourself to reclaim the space once you trust the new
  index.
- Reindexing advances revisions, so reverting the two values no longer restores retrieval from the
  old collection — its points carry revisions that are no longer active. Roll back **before**
  reindexing, or accept re-embedding with bge-m3 again.

## Verification

| Check | Result |
| --- | --- |
| Ollama returns 768-dimensional normalized vectors (single and batched) | Verified |
| LangChain `OllamaEmbeddings` round trip at 768 dims, matching passage ranked first | Verified |
| Prefix vs plain-text ranking comparison | Verified — prefixes do not help |
| Backend regression suite | **179 passed** (177 before this change) |
| `ensure_store` guard for a foreign collection | Covered by two new tests |
| `docker compose up --build -d` with the new values | Healthy; `/api/settings` → `embedding_model: embeddinggemma-2:740m`; `/api/status` → `ollama.ready` |
| `local_rag_embeddinggemma2_740m_v1` after first embedding | size **768**, `Cosine`, payload indexes, **1858 points** |
| `local_rag_bge_m3_v1` after the switch | size **1024**, **1858 points** — untouched |
| Reindex of the 6 existing sources | 6/6 `ready`, 1858 chunks re-embedded in ≈21 minutes |
| Live retrieval across three libraries, including a Malay question | Jev reranked 50 candidates per question; answers cited real passage text (OCR text and generated visual descriptions included) |
| `scripts/local_model_smoke.py` | **PASS** — 768 dimensions, bilingual cited answers |
| `scripts/pipeline_smoke.py` | **PASS** — Markdown, HTML, image, PDF and URL all ready; 5 English and 2 Malay citations |

Reproduce the model-level checks without touching stored data:

```bash
curl -s http://localhost:11434/api/embed -d '{"model":"embeddinggemma-2:740m","input":"hello"}' \
  | python3 -c "import json,sys; print(len(json.load(sys.stdin)['embeddings'][0]))"
```

Logs and the exact command lines, including the two environment values `scripts/pipeline_smoke.py`
needs neutralised on a deployment whose `.env` enables Jev page routing, are in
[VERIFICATION.md](VERIFICATION.md).

## Privacy and limitations

Nothing about data flow changes: embeddings are still produced locally by your own Ollama endpoint,
and Qdrant Cloud still stores chunk text, provenance and vectors — now at 768 dimensions instead of
1024. No new provider, credential or network destination is involved, and no content leaves the
machine for embedding.

- Retrieval quality is only as good as the model on your corpus. The probe above is small and
  synthetic; validate on your own bilingual documents before deleting the old collection.
- The declared-vs-actual width mismatch is Ollama metadata, not an application assumption. If a
  future runtime honored the declared 512 width, the existing dimension guard would raise a safe
  error rather than write incompatible vectors.

## Rollback

Set `EMBEDDING_MODEL=bge-m3:567m` and `QDRANT_COLLECTION=local_rag_bge_m3_v1` in `.env`, revert the
tracked defaults in `backend/app/config.py` and `compose.yaml`, and run `docker compose up -d`. The
old collection still holds the bge-m3 vectors, so this is faithful **only if no source has been
reindexed yet**; otherwise reindex the affected sources again after reverting. No schema or code
rollback is involved.
