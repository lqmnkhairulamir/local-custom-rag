# Jev: relevance reranking through jev-reranker

Supersedes the previous "focused reranking and buffered answer checking" integration. Jev now has
**one** role: relevance reranking/filtering of retrieved passages. The draft answer is never sent
to TypeSafe and is never withheld from the reader.

Guides: [hotchpotch/jev-reranker](https://github.com/hotchpotch/jev-reranker) ·
[Introducing jev-reranker](https://huggingface.co/blog/hotchpotch/introducing-jev-reranker).

## What the library is (and is not)

`jev-reranker` is a **client library for the same TypeSafe Jev API** already in use: same
`TYPESAFE_API_KEY`, same `https://api.typesafe.ai/v1/systemone` endpoint, same `jev-latest` model,
still billed per use. It is not a local model, not a self-hosted service, and it removes no cloud
dependency. What it replaces is the hand-written `httpx` client:

| Before | After |
| --- | --- |
| One pointwise request per passage, hand-built `state`/`questions` JSON | One listwise request per split, built by the library |
| Local 45 s timeout, 3 attempts, `2**n` backoff | `JEV_TIMEOUT_SECONDS` per I/O, `JEV_MAX_RETRIES + 1` attempts, jitter, `Retry-After` respected |
| Manual response validation | Library validation plus the application's own result-shape guard |
| App-specific relevance prompt with passage metadata in `state` | Library's built-in relevance preset over plain passage text |
| `has_hallucination` draft check | **Removed** — the library has no answer-checking API |

## Implemented behavior

1. **Retrieve:** Qdrant returns the top `TOP_K` candidates across every selected library, filtered
   by `COSINE_SCORE_MIN` and by source/revision validity — unchanged.
2. **Rerank/filter:** every eligible candidate's `page_content` goes into one listwise
   `a_relevance_rerank` call. Passages scoring `>= JEV_RELEVANCE_MIN` survive, ordered by Jev
   relevance, then cosine similarity, then original retrieval order, and only then sliced to
   `MAX_EVIDENCE`. Summarisation happens after ordering, so a strong later candidate cannot be
   lost to an early evidence-limit break.
3. **Answer:** the surviving passages build the same evidence prompt as before and the answer
   streams token-by-token through the same SSE path used when Jev is disabled.

There is no buffered draft, no answer check, no verification abstention, no injection classifier
and no regeneration loop. A rerank failure is an `error` event, never a silent unranked fallback.

## Client construction

Built once, lazily, on the first rerank, so an unconfigured app still starts:

```python
JevReranker(api_key=cfg.typesafe_key, model=cfg.typesafe_model, mode='listwise',
            document_max_length=None, dotenv_path=None,
            timeout=cfg.jev_timeout, max_retries=cfg.jev_max_retries)
```

- `mode='listwise'` — the library's default and the fastest arrangement; far fewer requests than
  one-per-passage, and the mode measured in the library's own NanoHotpotQA results.
- `document_max_length=None` — passages are sent whole. The library's 4000-character default would
  silently score a prefix of longer OCR pages.
- `dotenv_path=None` and an explicit `api_key` — the application's own configuration stays
  authoritative; a stray `.env` cannot supply a key the app considers missing.
- `detail` stays off: the library's execution detail records document text.
- The library's `JEV_MODEL` environment variable is deliberately not used; `TYPESAFE_MODEL` remains
  the single source for the model name.

## Environment changes

```dotenv
JEV_ENABLED=true
TYPESAFE_MODEL=jev-latest
JEV_RELEVANCE_MIN=0.2
JEV_TIMEOUT_SECONDS=120
JEV_MAX_RETRIES=2
```

- `JEV_RELEVANCE_MIN` is **re-tuned from 0.45 to 0.2**. The listwise preset scores on an absolute
  evidence scale with explicit anchors (0.0 unrelated or wrong referent, 0.1 topic overlap only,
  0.3 limited support, 0.5 useful partial evidence, 0.8 strong answer or linking evidence, 1.0
  clear direct evidence), so the previous pointwise floor is not comparable. Re-measure on your
  corpus with `PROBE_ALL_RELEVANCE=1` before raising it.
- `JEV_CONTRADICTION_MIN` is **removed** with the answer checker; a stale value in `.env` is
  ignored.
- `JEV_TIMEOUT_SECONDS=120` is larger than the old 45 s because one request now carries the whole
  candidate set; `JEV_MAX_RETRIES=2` keeps three attempts total, as before.
- `TYPESAFE_API_KEY`, `TYPESAFE_MODEL`, `JEV_ENABLED`, `TOP_K` and `MAX_EVIDENCE` are unchanged.

## Files that changed, and the isolation that held

Only the JEV seam changed in code: `backend/app/providers.py` (client, `rerank`, `status`),
`backend/app/config.py` (thresholds, timeout, retries), `backend/app/answering.py` (single
streaming path), and `backend/pyproject.toml` + `backend/uv.lock` (the dependency).

Dropping answer checking is user-visible, so the following text-only consequences were applied:
the privacy disclosure in `backend/app/main.py`, three label strings in `frontend/src/App.tsx`, and
the frontend test expectations. Three Jev scripts were rewritten around relevance-only behavior and
the checker-calibration script `scripts/jev_diagnose.py` was deleted.

**Unchanged:** Qdrant retrieval and filtering, Ollama chat/embeddings and the scheduler, ingestion and chunking, the SQLite schema and stored history, the REST/SSE contract (event names, request/response fields, `jev_enabled`), Cloudflare Tunnel, Compose services, networks and volumes, and the Dockerfile. No vector, schema or data migration was needed. The parser itself was replaced separately afterwards (Docling text layer plus a routed Ollama OCR model, Tesseract removed); see [JEV_OCR_ROUTING.md](JEV_OCR_ROUTING.md).

## Verification

| Check | Result |
| --- | --- |
| Backend regression suite | **127 passed** |
| Frontend regression suite | **21 passed** |
| Frontend production build | Passed |
| `docker compose config` / frozen Docker build | Passed |
| Deterministic Jev acceptance (`scripts/jev_focused_smoke.py`) | Passed |
| Single listwise request for all eligible candidates | Verified in the acceptance and contract tests |
| Zero answer-check requests | Verified in the acceptance mock |
| Real Chromium desktop/mobile UI | Passed; no console errors or overflow, theme colors preserved |
| Deployed stack health / frontend | Healthy / HTTP 200 on `127.0.0.1:5757` |
| `/api/status` on the deployed stack | `jev.ready` true; privacy text states no draft answer is sent |
| Live authenticated TypeSafe scoring | **Not run** — needs your credentials and consumes quota |

Logs: [deterministic acceptance](artifacts/jev-reranker-smoke.log),
[read-only browser check](artifacts/jev-ui-smoke.log),
[Docker build](artifacts/jev-reranker-build.log).

Reproduce the deterministic acceptance without mounting your production data:

```bash
docker run --rm -i local-rag-chatbot:latest python - < scripts/jev_focused_smoke.py
```

The deterministic acceptance runs the real `jev-reranker` client against a **mock TypeSafe
transport** and a synthetic LLM. It verifies that three candidates are scored in **one** request
with no answer-check question, that tokens stream rather than arriving in one buffered block, that
an all-below-floor corpus abstains without calling the LLM, and that a 401 produces an error with
nothing persisted. It makes no authenticated TypeSafe call and writes no vectors.

Contract tests cover the wire format the library emits (endpoint, `Authorization`, `model`,
listwise `state.documents`, per-document `doc_N` questions), explicit-key precedence over
`TYPESAFE_API_KEY`, one-request-per-call reuse of the client, floor boundaries, tie ordering,
untruncated long passages, bounded retries with safe messages, context-limit mapping, malformed
responses, invalid result shapes, and fail-closed behavior with missing credentials.

Authenticated live scoring was **not** re-run as part of this change: `scripts/cloud_check.py` and
`scripts/jev_pipeline_probe.py` are the deliberate, quota-consuming ways to do that, and the new
0.2 floor should be confirmed against your own corpus there.

## Privacy and limitations

TypeSafe receives the query with bounded recent question context and the retrieved passage text.
It no longer receives the generated answer, and original files/images remain local. The UI and API
privacy text were updated accordingly.

- The relevance floor is a heuristic, not a correctness guarantee, and the library's anchors are
  instructions to the model, not a rescaling of its output.
- Jev decides *which* passages reach the model and in what order. Grounding, citations and
  insufficient-evidence abstention now rest entirely on the answering prompt: an unsupported claim
  in the reply is no longer detected by any automated check.
- Very long candidate sets are split into a few requests by the library's budgets, and scores from
  a partitioned request are not guaranteed to match an unsplit one. A passage that cannot fit any
  request raises a dedicated, safe error.
- Usage is still billed by TypeSafe; listwise scoring reduces the number of requests rather than the
  amount of text scored.

## Rollback

Revert `backend/pyproject.toml`, `backend/uv.lock`, `backend/app/{config,providers,answering,main}.py`,
the frontend strings, the tests/scripts and the config/docs listed above, then re-run `uv lock`.
No data, vector or schema rollback is involved.
