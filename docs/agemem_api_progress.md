# Agemem API — Progress Report

## Status: Phase 1 Complete

Date: 2026-03-27

---

## What We Built

A FastAPI-based HTTP API layer on top of the existing Agemem framework. Phase 1 delivers the application skeleton plus one working endpoint: document ingestion.

### Files Created

```
api/
  __init__.py
  app.py              # FastAPI app factory, CORS, /health, uvicorn runner
  v1/
    __init__.py
    router.py          # V1 router — aggregation point for all v1 endpoints
    schemas.py         # Pydantic request/response models
    documents.py       # POST /documents/ingest

tests/
  test_api_documents.py  # 7 tests, all passing
```

### Files Modified

- `pyproject.toml` — added `fastapi`, `uvicorn`, `[project.optional-dependencies] dev` group with `pytest`

### How to Run

```bash
uv sync --extra dev              # install everything
uvicorn api.app:app --reload     # start the server
# http://localhost:8000/docs     # Swagger UI
```

```bash
uv run python -m pytest tests/test_api_documents.py -v   # run tests
```

---

## Architecture Decisions

### 1. FastAPI over Flask / Django / raw ASGI

FastAPI is async-native, has Pydantic validation built in, auto-generates OpenAPI docs, and is the de facto standard for Python API services. The project already uses `httpx` (FastAPI's test client stack), so no new ecosystem.

### 2. Application factory pattern (`create_app()`)

The app is built by a `create_app()` function rather than a top-level singleton. This makes testing clean — each test gets its own app instance — and allows future programmatic configuration (e.g., different CORS/middleware per environment).

### 3. Versioned router structure (`/api/v1/`)

All endpoints live under `/api/v1/`. The `api/v1/router.py` file aggregates sub-routers. When v2 arrives, we add `api/v2/` without touching v1. Individual domains (documents, chat, memory) each get their own file and router.

### 4. Direct function call for ingestion (not through Orchestrator)

The ingest endpoint calls `tools.corpus.ingest_document()` directly — the same function the Orchestrator uses via ToolExecutor. The ingest logic is already decoupled from the Orchestrator (it's a standalone function), so wiring it to an API endpoint was clean. No need to spin up an entire Orchestrator instance just to ingest a file.

### 5. Synchronous ingestion for now

PDF processing via Docling can take minutes. Phase 1 keeps the endpoint synchronous (request blocks until done). This mirrors existing CLI behavior and keeps the foundation simple. Background tasks with job status polling are a Phase 2 concern.

### 6. Environment variable configuration

- `API_HOST` — bind address (default: `0.0.0.0`)
- `API_PORT` — bind port (default: `8000`)
- `API_CORS_ORIGINS` — comma-separated origins (default: `*`)

Consistent with how the rest of Agemem is configured (env vars everywhere).

---

## Rules and Conventions Established

### Testing rule: always use `uv run`

Tests must be run with:
```bash
uv run python -m pytest tests/<file>.py -v
```

**Never** run bare `pytest` — it may resolve to a global install that uses a different Python than the project venv. This is documented here because it was a real problem (see below).

### Dependency rule: dev dependencies go in optional-dependencies

`pytest` and test-only packages live under `[project.optional-dependencies] dev`, not in the main `dependencies` list. Install with `uv sync --extra dev`.

### Schema rule: every endpoint has Pydantic request/response models

All API endpoints define explicit `BaseModel` schemas in `api/v1/schemas.py`. No raw dict passing. This gives us validation, OpenAPI docs, and type safety for free.

### Error handling rule: pre-validate before calling business logic

The ingest endpoint checks file existence and file type *before* calling `ingest_document()`. This produces clean HTTP status codes (404, 422) instead of bubbling up raw error strings as 500s.

---

## Problem We Faced and How We Fixed It

### Problem: `uv run pytest` could not find `fastapi`

**Symptom:** `uv run pytest tests/test_api_documents.py` failed with `ModuleNotFoundError: No module named 'fastapi'`, even though `uv sync` had just installed it.

**Root cause:** Two separate issues compounded:
1. `pytest` was not installed in the project's `.venv`. It only existed as a global `~/.local/bin/pytest` binary linked to the system Python 3.12.
2. When `uv run` resolves a command like `pytest`, it checks `PATH`. The global `~/.local/bin/pytest` was found first, so `uv run pytest` executed the system Python's pytest — which had no access to the venv's packages (including `fastapi`).

**Fix:** Added `pytest` to `[project.optional-dependencies] dev` in `pyproject.toml` and ran `uv sync --extra dev`. Now pytest lives inside the project venv, and `uv run python -m pytest` reliably uses the venv's Python with all dependencies available.

**Lesson:** In uv-managed projects, always run tests via `uv run python -m pytest`, not bare `pytest`. And ensure `pytest` is declared as a project dependency (even if optional), not relied on as a global install.

---

## Current Endpoint Summary

| Method | Path | Description | Status |
|--------|------|-------------|--------|
| GET | `/health` | Health check | Working |
| POST | `/api/v1/documents/ingest` | Ingest .md or .pdf into corpus | Working |

---

## Possible Next Steps (Ordered by Priority)

### Phase 2a: Chat endpoint
- `POST /api/v1/chat` wrapping `Orchestrator.chat()`
- Requires session management: each client gets its own Orchestrator instance (STM/LTM are stateful)
- Options: in-memory dict keyed by session_id, or Redis-backed store
- This is the highest-value endpoint — it unlocks real conversational access

### Phase 2b: Background ingestion jobs
- `POST /api/v1/documents/ingest` returns a job_id immediately
- `GET /api/v1/documents/ingest/{job_id}/status` polls progress
- Uses FastAPI BackgroundTasks or a simple in-memory task tracker
- Essential for large PDFs that take minutes with Docling

### Phase 2c: Session management
- `POST /api/v1/sessions` — create a new session (spins up an Orchestrator)
- `DELETE /api/v1/sessions/{id}` — tear down
- `GET /api/v1/sessions/{id}/memory` — LTM snapshot
- `GET /api/v1/sessions/{id}/stats` — STM stats
- Needed before multi-frontend support is real

### Phase 2d: Authentication
- API key middleware
- Per-session isolation
- Depends on deployment context (internal tool vs. public service)

### Phase 3: Streaming responses
- `POST /api/v1/chat/stream` with SSE (Server-Sent Events)
- Requires async wrapper around the Orchestrator's LLM call loop
- High UX value for frontend integrations

---

## Key Existing Code That the API Reuses

| Component | Location | How it's used |
|-----------|----------|---------------|
| `ingest_document()` | `tools/corpus.py:371` | Called directly from the ingest endpoint |
| `OrchestratorFactory.build()` | `core/factory.py:75` | Will be used by chat endpoint to create per-session orchestrators |
| `AgememConfig` | `core/config.py:91` | Configuration dataclass, env-driven |
| `LTMStore` / `STMContext` | `memory/` | Stateful stores bound to Orchestrator instances |
