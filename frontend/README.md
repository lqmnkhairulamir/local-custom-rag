# Frontend

The React, TypeScript and Vite interface for [Local RAG](../README.md).

## Develop

Requires Node.js 20.19+ or 22.12+.

```bash
npm ci
npm run dev        # development server; proxies /api to http://localhost:5757
npm test
npm run build      # type-checks, then writes dist/ for the backend to serve
```

Start the backend first; the [main README](../README.md#quick-start) shows how. If you cannot stay signed in through the development server, set `SESSION_COOKIE_SECURE=false` in `.env` for local use and recreate the `chatbot` container.

The frontend needs no environment variables or keys. Model and database settings stay on the server.

## Source files

| File | Contents |
| --- | --- |
| `src/App.tsx` | Sign-in, chat, knowledge library, settings and the account console |
| `src/api.ts` | API types, requests and the streaming chat client |
| `src/theme.ts` | System, light and dark themes, saved in the browser |
| `src/styles.css` | All styles |

## Behaviour to know about

- **Sessions:** the backend sets an HttpOnly cookie. A `401` from any request returns the user to the sign-in screen.
- **Provider status:** `GET /api/status` reports `llamacpp`, `pgvector`, `d3_mini` and `ocr`.
- **Reranking:** the `jev_enabled` setting turns D3-Mini reranking on or off. The name is left over from an earlier reranker.
- **Chat:** answers arrive as server-sent events. Stopping an answer aborts the request.
- **Ingestion progress:** active jobs are polled every three seconds. A single failed poll is ignored; a warning appears only after contact is lost for longer.
- **Untrusted content:** raw HTML in answers is not rendered, and only `http` and `https` source links are allowed.
- **Generated text:** image descriptions written by a model are labelled separately from the original text.

## Tests

The tests cover sign-in, chat streaming, citations, conversation titles, provider status, themes and the account console. They use mocked responses, so check uploads, PDF previews and real answers against a running backend.
