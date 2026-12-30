# Shared API contract

Base `/api`. JSON errors `{detail: string}`. No secrets in responses.

## Session

Every `/api` route requires the session cookie issued by `/auth/login` or `/auth/register`
(HttpOnly, `SameSite=Lax`, `Secure` on the public deployment; 14-day sliding lifetime) **except**
`/health`, `/status`, `/auth/login`, `/auth/register` and `/auth/me`, which answer with `401
{detail:"Sign in to continue."}` when signed out. Every other route answers `401` without a valid
session, including routes for identifiers that do not exist, so neither a wrong password nor an
unknown username can be told apart, and one account can never observe another account's data. A
request for another account's knowledge base, source, conversation or file is `404` with the same
wording as a missing row. An account whose password was reset by an administrator gets `403
{detail:"Password change required.",password_change_required:true}` on every data route until it
chooses its own password. Non-API paths serve the frontend bundle (login screen included).

- POST `/auth/register`: `{username,password}` -> 201 `{user}` and a session cookie. `username`
  3–64 characters of letters, digits, dot, underscore, hyphen (stored case-insensitively);
  `password` at least 8 characters using two of lowercase/uppercase/digits/symbols and not equal to
  the username. 400 policy violation, 409 username taken, 403 when registration is closed.
- POST `/auth/login`: `{username,password}` -> 200 `{user}` and a session cookie. 401
  `Invalid username or password.` for both a wrong password and an unknown username; 423 while the
  account is locked (5 failures, 15 minutes by default, cleared by any success).
- POST `/auth/logout`: no body -> 204, deletes the session row and clears the cookie.
- GET `/auth/me`: `{user}` or 401. `user` is
  `{id,username,is_admin,must_change_password,created_at}`.
- POST `/auth/password`: `{current_password,new_password}` -> 204. 401 wrong current password, 400
  policy violation or reuse. Every other session of that account is invalidated.
- GET `/admin/users` (administrator only, otherwise 404): array
  `{id,username,is_admin,must_change_password,created_at,kb_count,conversation_count,source_count}`.
  Never includes password hashes, session tokens, or any content.
- GET `/admin/overview` (administrator only): `{legacy_sources,registration_open,self}`.
  `legacy_sources` counts the administrator's own sources that predate per-account vector
  filtering and therefore need a reindex before they contribute evidence again.
- DELETE `/admin/users/{id}` (administrator only) -> 202 `{ok,sources_pending_cleanup}`. 400 for
  your own account or the last administrator, 404 unknown. Cascades knowledge bases, conversations
  and sessions immediately and queues the sources' local files and vectors for background cleanup.
- POST `/admin/users/{id}/password` (administrator only): `{new_password}` -> 204. Sets a temporary
  password, forces a change at next sign-in and signs that account out everywhere.

## Data

Each account sees only its own knowledge bases, sources and conversations; every chat request
re-checks that the conversation and each selected `kb_id`/`source_id` belong to the caller, and
retrieval additionally filters Qdrant on the owner recorded in the vector payload.

- GET `/health`: `{status:"ok"}` liveness. GET `/status`: `{ollama:{ready:boolean,detail:string},qdrant:{ready:boolean,detail:string},jev:{ready:boolean,detail:string},ocr:{ready:boolean,detail:string},settings:{chat_model:string,embedding_model:string,jev_enabled:boolean},privacy:string}` readiness; provider network failures should not prevent UI startup.
- GET `/knowledge-bases`: array `{id,name,created_at}`. POST same with `{name}`. DELETE `/knowledge-bases/{id}`.
- GET `/sources?kb_id=...&offset=0&limit=50`: `{items:Source[],total:number}`. Source `{id,kb_id,name,kind,url:string|null,status,stage,progress:number (0–100 inclusive),error:string|null,chunk_count:number,created_at}`.
- POST `/sources/upload`: multipart `kb_id` and `files` (repeated); 202 `{sources:Source[]}`.
- POST `/sources/url`: `{kb_id,url}`; 202 Source.
- GET `/sources/{id}`: Source. GET `/sources/{id}/preview`: `{source:Source,text:string,artifacts:[{name,url,kind}],generated_descriptions:boolean,blocks?:[{text,kind,page,section}]}`. Blocks distinguish `visual_description` from original `ocr`/`text`; the compatibility `text` field may contain both. GET `/sources/{id}/original`: original file, safe Content-Disposition. GET `/sources/{id}/artifacts/{name}`: safe asset file path single basename.
- POST `/sources/{id}/retry`, POST `/sources/{id}/reindex`, POST `/sources/{id}/cancel`: Source. DELETE `/sources/{id}`.
- GET `/conversations`: array `{id,title,created_at,updated_at}`; POST `{title?:string}` returns conversation. Without a title, the conversation is created with the placeholder `New conversation` and is named from its first chat turn (see `/chat`). GET `/conversations/{id}`: `{id,title,messages:Message[]}`. PATCH `/conversations/{id}` with `{title}` (1–150 characters, surrounding whitespace trimmed, blank rejected with 400) renames it and returns the conversation; messages and list ordering are unchanged, and a title set this way is never overwritten by automatic naming. DELETE `/conversations/{id}`. **Start-up may name conversations without any request:** every start, conversations still holding the placeholder are named from their first question (deterministic, offline) and a bounded background pass then replaces those names with model titles (`CHAT_BACKFILL_MODEL`, `CHAT_BACKFILL_LIMIT`). Naming updates `updated_at`, so named conversations lead the activity-ordered list; a title set with PATCH is never a candidate.
- Message `{id,role:"user"|"assistant",content,status:"complete"|"interrupted"|"error",citations:Citation[],created_at}`.
- Citation `{id:string,source_id:string,name:string,page:number|null,section:string|null,text:string,kind:string,url:string|null}`; `id` is prompt marker (e.g. S1).
- POST `/chat`: `{conversation_id,message,kb_ids:string[],source_ids?:string[],jev_enabled?:boolean}` returns SSE (`event: status/token/citations/title/complete/error`, `data: JSON`). status `{message:string}`; token `{text:string}`; citations `{citations:Citation[]}`; title `{conversation_id:string,title:string}`; complete `{message_id:string}`; error `{message:string}`. fetch streaming required, not EventSource. The `title` event is emitted only for the conversation's first turn while its title is still the placeholder: the title is generated locally (bounded prompt, `CHAT_AUTO_TITLE`, `CHAT_TITLE_TIMEOUT_SECONDS`) with a deterministic fallback derived from the question, is persisted before the event is sent, and arrives between `citations` and `complete`. Failure to name a conversation never produces an `error` event; the placeholder simply remains.
- GET `/settings`: `{chat_model,embedding_model,jev_enabled,top_k,max_evidence,auto_title}`. `auto_title` is read-only: `true` means this build names conversations (first turn plus start-up backfill) and therefore emits the `/chat` `title` event, `false` means `CHAT_AUTO_TITLE` disabled it. PATCH `/settings`: configurable `jev_enabled:boolean,top_k:number,max_evidence:number` only (`auto_title` is rejected with 422). These apply to the whole server, so PATCH is for administrators only and returns 403 to anyone else; every signed-in user may GET. Keys configured via environment, never browser.

With Jev enabled, the server scores every eligible retrieved passage in one listwise TypeSafe request, keeps passages at/above `JEV_RELEVANCE_MIN`, orders them by relevance then cosine then retrieval order, and slices to `MAX_EVIDENCE`. A `status` event describes the rerank; answer tokens then stream exactly as they do with Jev disabled. There is no buffered draft, answer check or verification abstention: rerank/network failure is an `error`, never a silent unranked fallback, and no ungrounded abstention is produced by Jev itself. Event names, request/response fields and stored message schema are unchanged. TypeSafe receives the query with bounded recent question context and the retrieved passage text only; the generated answer is never sent, and original images remain local.

Frontend polls source statuses every 3s only while jobs active. Citation preview uses source preview, original PDF URL + #page=N, HTML/Markdown sanitized. Deleted source produces 404 and must show explicit unavailable state.
