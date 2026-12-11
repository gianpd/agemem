# AgeMem API Specification

**Version:** 0.1.0
**Protocol:** HTTP/JSON (REST)
**Content-Type:** `application/json` unless otherwise noted
**Base URL:** `http://<host>:<port>/api/v1`

---

## Overview

AgeMem is a memory-augmented agent framework. The API exposes two main capabilities:

1. **Conversational agent** — a `/chat` endpoint backed by a per-user orchestrator with short-term memory (STM), long-term memory (LTM), and a configurable toolset (corpus search, web search, document ingestion, browser automation).
2. **Document pipeline** — endpoints to upload, ingest, list, and query documents, scoped per user via the `X-Agemem-User-ID` header.

Every request is isolated to a user. The server manages per-user orchestrator sessions in memory with LRU eviction (max 50 concurrent users).

---

## Authentication

### Single-User Endpoints

All `/chat`, `/documents`, and `/retrieval` endpoints require the `X-Agemem-User-ID` header.

```
X-Agemem-User-ID: <string>
```

The value must contain only alphanumeric characters, dashes, and underscores (`[a-zA-Z0-9\-_]+`, max 64 chars). Requests with a missing or malformed header receive `401` or `400` respectively.

### Multi-Tenant Endpoints

All `/tenant/chat` endpoints require two headers for two-level isolation:

```
X-Agemem-Tenant-ID: <string>  (required)
X-Agemem-Org-ID: <string>     (optional, defaults to tenant_id)
```

- **Tenant** = Agent role (shared system prompt, configurable tools)
- **Org** = Customer isolation (private LTM, private corpus, private STM)

Both values follow the same format rules as `X-Agemem-User-ID`.

This isolation model creates separate directories:
- `agent_memory/tenants/{tenant_id}/{org_id}/`
- `corpus/tenants/{tenant_id}/{org_id}/`

---

## Endpoints

### System

#### `GET /health`

Health check. No authentication required.

**Response `200`:**

```json
{
  "status": "ok",
  "version": "0.1.0"
}
```

---

### Chat

The chat endpoint sends a message to the user's orchestrator agent. The agent maintains conversation context across turns (STM), accumulates learned facts (LTM), and can invoke tools autonomously to search documents, browse the web, or ingest new files.

#### `POST /api/v1/chat`

**Request body:**

```json
{
  "message": "string  (required, min 1 char)",
  "images": ["string"]  (optional, base64-encoded images)
}
```

| Field | Type | Description |
|---|---|---|
| `message` | `string` | User message to send to the orchestrator (required). |
| `images` | `array[string]` | Optional base64-encoded images (data URI or raw base64). Supports JPEG, PNG, WebP, GIF. |
```

**Headers:**

```
X-Agemem-User-ID: alice
```

**Response `200`:**

```json
{
  "response": "The agent's reply as a plain string.",
  "diagnostics": {
    "turn": 5,
    "stm_tokens": 2340,
    "stm_utilisation": 0.39,
    "stm_messages": 8,
    "ltm_entries": 3,
    "tool_calls": [
      {
        "name": "grep_corpus",
        "success": true,
        "duration_ms": 120.5,
        "result_preview": "First 200 chars of tool output..."
      }
    ],
    "memory_ops": [
      {
        "op": "promote",
        "detail": "Promoted fact about project deadline to LTM"
      }
    ],
    "learning_score": 0.72,
    "latency_ms": 1850.3
  }
}
```

**Field reference:**

| Field | Type | Description |
|---|---|---|
| `response` | `string` | The agent's reply. |
| `diagnostics.turn` | `integer` | Current turn index in the session. |
| `diagnostics.stm_tokens` | `integer` | Token count currently in short-term memory. |
| `diagnostics.stm_utilisation` | `float` | STM fill ratio (0.0–1.0). |
| `diagnostics.stm_messages` | `integer` | Number of messages in the STM window. |
| `diagnostics.ltm_entries` | `integer` | Number of facts in long-term memory. |
| `diagnostics.tool_calls` | `array` | Tools invoked by the agent during this turn. |
| `diagnostics.memory_ops` | `array` | Memory operations applied (promote, compress, etc.). |
| `diagnostics.learning_score` | `float \| null` | How much the agent learned this turn (0.0–1.0). |
| `diagnostics.latency_ms` | `float` | End-to-end latency for this turn in milliseconds. |

---

#### `GET /api/v1/chat/status`

Returns whether an active session exists for the user.

**Response `200`:**

```json
{
  "active": true,
  "turn": 5,
  "stm_tokens": 2340,
  "stm_utilisation": 0.39,
  "ltm_entries": 3
}
```

---

#### `GET /api/v1/chat/stats`

Detailed short-term memory statistics.

**Response `200`:**

```json
{
  "tokens": 2340,
  "utilisation": 0.39,
  "messages": 8,
  "pinned": 1,
  "overflow_risk": false
}
```

---

#### `POST /api/v1/chat/memory/search`

Search the user's Long-Term Memory for relevant entries.

**Request body:**

```json
{
  "query": "refund policy",
  "top_k": 5,
  "expand_query": false
}
```

| Field | Type | Default | Description |
|---|---|---|---|
| `query` | `string` | (required) | Search query string. |
| `top_k` | `integer` | `5` | Maximum results (1–50). |
| `expand_query` | `boolean` | `false` | Enable query expansion for broader coverage. |

**Response `200`:**

```json
{
  "results": [
    {
      "entry_id": "abc123",
      "content": "User prefers concise answers.",
      "learning_score": 0.85,
      "source_turn": 3,
      "updated_at": 1709254800.0,
      "access_count": 2,
      "tags": ["preference"]
    }
  ],
  "total": 1,
  "query": "refund policy",
  "search_type": "semantic"
}
```

---

#### `GET /api/v1/chat/memory`

Inspect all long-term memory entries.

**Response `200`:**

```json
{
  "entries": [
    {
      "entry_id": "ltm_001",
      "content": "User prefers concise answers without bullet points.",
      "learning_score": 0.85,
      "source_turn": 3,
      "tags": ["preference", "communication"]
    }
  ],
  "total": 1
}
```

---

#### `GET /api/v1/chat/tools`

List tools available to the agent in this session.

**Response `200`:**

```json
{
  "tools": [
    {
      "name": "mcp__uwot__search_web",
      "description": "Search the web and return ranked results (title, URL, snippet)."
    },
    {
      "name": "grep_corpus",
      "description": "Search document body text using a keyword or regex pattern."
    }
  ]
}
```

---

#### `POST /api/v1/chat/clear`

Reset short-term memory. LTM is preserved.

**Response `200`:**

```json
{
  "status": "ok",
  "message": "STM cleared. LTM retained."
}
```

---

#### `POST /api/v1/chat/forget`

Wipe all long-term memory entries.

**Response `200`:**

```json
{
  "status": "ok",
  "message": "LTM wiped."
}
```

---

### Tenant Chat

Multi-tenant endpoints with two-level isolation (tenant + org). Each tenant gets a custom agent role with its own system prompt and tool configuration.

#### `POST /api/v1/tenant/chat`

Send a message to a tenant+org isolated Orchestrator.

**Headers:**

```
X-Agemem-Tenant-ID: example-tenant  (required)
X-Agemem-Org-ID: customer-123           (optional, defaults to tenant_id)
```

**Request body:**

```json
{
  "message": "string  (required, min 1 char)",
  "images": ["string"]  (optional, base64-encoded images)
}
```

**Response `200`:**

Same structure as `/api/v1/chat` — returns `ChatResponse` with `response` and `diagnostics`.

---

#### `GET /api/v1/tenant/chat/status`

Check whether an active session exists for the tenant+org.

**Headers:** Same as tenant chat.

**Response `200`:**

```json
{
  "active": true,
  "turn": 5,
  "stm_tokens": 2340,
  "stm_utilisation": 0.39,
  "ltm_entries": 3
}
```

---

#### `POST /api/v1/tenant/chat/clear`

Reset STM context for the tenant+org. LTM is retained.

**Response `200`:**

```json
{
  "status": "ok",
  "message": "Tenant STM cleared. LTM retained."
}
```

---

#### `POST /api/v1/tenant/chat/forget`

Wipe all LTM entries for the tenant+org.

**Response `200`:**

```json
{
  "status": "ok",
  "message": "Tenant LTM wiped."
}
```

---

#### `POST /api/v1/tenant/chat/memory/search`

Search the tenant+org's Long-Term Memory.

**Request body:**

```json
{
  "query": "project deadline",
  "top_k": 5,
  "expand_query": false
}
```

**Response `200`:**

Same structure as `/api/v1/chat/memory/search`.

---

#### `GET /api/v1/tenant/chat/memory`

List all LTM entries for the tenant+org (full dump, sorted by learning_score descending).

**Response `200`:**

```json
{
  "results": [
    {
      "entry_id": "abc123",
      "content": "User prefers concise answers.",
      "learning_score": 0.85,
      "source_turn": 3,
      "updated_at": 1709254800.0,
      "access_count": 2,
      "tags": ["preference"]
    }
  ],
  "total": 1,
  "query": "",
  "search_type": "list"
}
```

---

#### `POST /api/v1/tenant/chat/corpus/upload`

Upload a document to the tenant+org isolated corpus.

**Headers:** Same as tenant chat.

**Request (multipart/form-data):**

```
file:        (required) The file to upload
doc_type:    (optional) Document type label. Default: "document"
labels:      (optional) NER label set. Default: "generic"
```

**Response `200`:**

```json
{
  "success": true,
  "doc_id": "contract_001",
  "filename": "lease.pdf",
  "tenant_id": "example-tenant",
  "org_id": "customer-123",
  "message": "Successfully ingested PDF.\n\ndoc_id: contract_001"
}
```

---

#### `POST /api/v1/tenant/chat/corpus/search`

Search documents in the tenant+org isolated corpus.

**Request body:**

```json
{
  "query": "termination clause",
  "max_results": 10
}
```

**Response `200`:**

```json
{
  "results": [
    {
      "doc_id": "hit-0",
      "snippet": "...matching text...",
      "score": 0.0
    }
  ],
  "total": 1,
  "query": "termination clause"
}
```

---

#### `GET /api/v1/tenant/chat/corpus/documents`

List all documents in the tenant+org isolated corpus.

**Response `200`:**

```json
{
  "documents": [
    {
      "doc_id": "contract_001",
      "title": "Lease Agreement",
      "type": "contract",
      "date": "2024-03-15"
    }
  ],
  "count": 1
}
```

---

### Quick Chat

Stateless, low-latency chat endpoint without orchestrator overhead. Ideal for simple RAG-style interactions.

#### `POST /api/v1/quick/chat`

Send a message with optional corpus grounding. No STM, no LTM, no tools — just a single LLM call with retrieved context.

**Headers:**

```
X-Agemem-User-ID: alice
```

**Request body:**

```json
{
  "message": "What is the refund policy?",
  "context": [
    {"role": "user", "content": "Previous question"},
    {"role": "assistant", "content": "Previous answer"}
  ],
  "corpus_search": true,
  "max_results": 3,
  "max_tokens": 512,
  "temperature": 0.2
}
```

| Field | Type | Default | Description |
|---|---|---|---|
| `message` | `string` | (required) | User message. |
| `context` | `array` | `[]` | Recent conversation (max 10 messages). Oldest first. |
| `corpus_search` | `boolean` | `true` | Whether to search corpus before generating. |
| `max_results` | `integer` | `3` | Corpus results to inject (1–5). |
| `max_tokens` | `integer` | `512` | Max LLM output tokens (128–1024). |
| `temperature` | `float` | `0.2` | LLM sampling temperature (0.0–1.0). |

**Response `200`:**

```json
{
  "response": "According to the policy document, refunds are processed within 14 days.",
  "sources": [
    {
      "doc_id": "policy_001",
      "snippet": "...retrieved text...",
      "score": 0.82
    }
  ],
  "latency_ms": 450.3
}
```

---

### Documents

Document endpoints manage the user's isolated corpus. Each user's documents are stored separately and cannot be accessed by other users.

#### `POST /api/v1/documents/upload`

Upload a file via multipart form data. Supported types: `.md` (Markdown), `.pdf`, and `.docx` (Word).

**Request:**

```
Content-Type: multipart/form-data

X-Agemem-User-ID: alice

Fields:
  file:        (required) The file to upload
  doc_type:    (optional) Document type label, e.g. "contract", "research". Default: "document"
  labels:      (optional) NER label set for entity extraction, e.g. "edilizia", "legal". Default: "generic"
```

**Response `200`:**

```json
{
  "success": true,
  "doc_id": "contract_2024_001",
  "filename": "lease_agreement.pdf",
  "status": "ok",
  "user_id": "alice",
  "message": "Successfully ingested PDF.\n\ndoc_id: contract_2024_001"
}
```

**Error responses:**

| Status | Condition |
|---|---|
| `401` | Missing `X-Agemem-User-ID` header |
| `400` | Invalid user ID format |
| `422` | Unsupported file type |
| `500` | Ingestion pipeline failure |

---

#### `POST /api/v1/documents/ingest`

Ingest a file by server-local path. Intended for server-side integrations (not client uploads).

**Request body:**

```json
{
  "path": "/data/docs/report.md",
  "doc_type": "research",
  "labels": "edilizia"
}
```

| Field | Type | Default | Description |
|---|---|---|---|
| `path` | `string` | (required) | Absolute or relative path on the server filesystem. Supports `.md`, `.pdf`, `.docx`. |
| `doc_type` | `string` | `"document"` | Document type label (e.g., contract, research). |
| `labels` | `string` | `"edilizia"` | NER entity extraction label set (PDF/DOCX only). |

**Response `200`:**

```json
{
  "success": true,
  "doc_id": "report_2024_q3",
  "message": "Successfully ingested markdown. doc_id: report_2024_q3"
}
```

---

#### `GET /api/v1/documents/list`

List all documents in the user's corpus.

**Response `200`:**

```json
{
  "documents": [
    {
      "doc_id": "contract_2024_001",
      "title": "Lease Agreement",
      "type": "contract",
      "date": "2024-03-15"
    }
  ],
  "count": 1
}
```

---

### Retrieval

Direct corpus search without involving the agent. Returns ranked snippets for the caller to process.

#### `POST /api/v1/retrieval/upload`

Identical to `/documents/upload` — accepts multipart file uploads into the user's isolated corpus. Returns a typed `UploadResponse`.

**Response `200`:**

```json
{
  "success": true,
  "doc_id": "contract_2024_001",
  "filename": "lease_agreement.pdf",
  "message": "Successfully ingested PDF.\n\ndoc_id: contract_2024_001"
}
```

---

#### `POST /api/v1/retrieval/query`

Search the user's corpus. Does not synthesize an answer — returns raw ranked results.

**Request body:**

```json
{
  "query": "termination clause notice period",
  "max_results": 10,
  "search_type": "keyword"
}
```

| Field | Type | Default | Description |
|---|---|---|---|
| `query` | `string` | (required) | Search query. |
| `max_results` | `integer` | `10` | Maximum results (1–100). |
| `search_type` | `string` | `"keyword"` | One of `keyword`, `semantic`, `hybrid`. |

**Response `200`:**

```json
{
  "results": [
    {
      "doc_id": "contract_2024_001",
      "title": "Lease Agreement",
      "snippet": "Section 8.2 — Either party may terminate this agreement with 30 days written notice...",
      "score": 0.82,
      "source_type": "keyword"
    }
  ],
  "total": 1,
  "query": "termination clause notice period",
  "search_type": "keyword"
}
```

---

## Communicating with the Agent

### How the agent handles documents

The chat agent has access to the same corpus tools available through the direct API. When you send a message via `/chat`, the agent can autonomously:

- **List documents** — discover what's in the corpus.
- **Search documents** — grep the corpus body text or search metadata.
- **Read documents** — retrieve full or partial document content.
- **Ingest documents** — add new files to the corpus by path.
- **Search the web** — look up external information.
- **Fetch URLs** — retrieve web page content.

You don't need to call the document endpoints directly if you prefer an agent-mediated workflow. The agent will invoke the right tool based on your message.

### Ingesting documents through chat

To have the agent ingest a document, send a message referencing the file path on the server:

```json
{
  "message": "Ingest the file /data/reports/q3_report.pdf as a research document"
}
```

The agent will call its `ingest_document` tool with the path, type, and label parameters extracted from your message.

### Uploading documents directly

For client-side file uploads, use the multipart upload endpoint instead of chat:

```
POST /api/v1/documents/upload
Content-Type: multipart/form-data
X-Agemem-User-ID: alice

file: <binary>
doc_type: research
labels: generic
```

After upload, the document is immediately available to the agent in subsequent chat turns.

### Retrieving documents through chat

To query the corpus conversationally:

```json
{
  "message": "What does the lease agreement say about termination?"
}
```

The agent will search the corpus, read relevant documents, and synthesize an answer. The `diagnostics.tool_calls` array in the response shows which tools were invoked.

### Retrieving documents directly

For programmatic access without the agent, use the retrieval endpoint:

```
POST /api/v1/retrieval/query
X-Agemem-User-ID: alice

{
  "query": "termination clause",
  "max_results": 5,
  "search_type": "keyword"
}
```

This returns raw ranked snippets without synthesis, suitable for feeding into your own LLM or processing pipeline.

---

## Typical Workflows

### 1. Upload then chat

```
1. POST /api/v1/documents/upload    — upload a PDF
2. POST /api/v1/chat                — ask questions about the document
3. POST /api/v1/chat                — continue the conversation
4. GET  /api/v1/chat/memory         — see what the agent learned
```

### 2. Query-only (no agent)

```
1. POST /api/v1/retrieval/upload    — upload a document
2. POST /api/v1/retrieval/query     — search the corpus directly
3. POST /api/v1/documents/list      — browse available documents
```

### 3. Agent-mediated ingestion

```
1. POST /api/v1/chat                — "Ingest /data/report.pdf as a contract"
2. POST /api/v1/chat                — "Summarize the key clauses"
3. POST /api/v1/chat                — "Compare with the previous contract"
```

---

## Session Lifecycle

### Single-User Sessions

- Sessions are created lazily on the first `/chat` request for a given user ID.
- STM persists across turns within a session. Use `POST /api/v1/chat/clear` to reset context.
- LTM accumulates learned facts across the session lifetime. Use `POST /api/v1/chat/forget` to wipe it.
- Sessions are held in memory with LRU eviction (max 50 concurrent users). Evicted session state is not persisted.

### Multi-Tenant Sessions

- Tenant sessions are created lazily on the first `/tenant/chat` request for a tenant+org pair.
- Each tenant gets its own system prompt from `tenants/{tenant_id}/system-prompt.md`.
- Each tenant+org pair gets isolated storage: `agent_memory/tenants/{tenant_id}/{org_id}/` and `corpus/tenants/{tenant_id}/{org_id}/`.
- Tenant sessions use the same LRU eviction mechanism (max 50 concurrent tenant+org pairs).

---

## Error Handling

All error responses follow this shape:

```json
{
  "detail": "Human-readable error description"
}
```

Common status codes:

| Code | Meaning |
|---|---|
| `400` | Invalid request (malformed user ID, bad parameters) |
| `401` | Missing `X-Agemem-User-ID` header |
| `404` | File not found (ingest by path) |
| `422` | Validation error (unsupported file type, invalid search_type) |
| `500` | Internal server error (ingestion failure, tool error) |

---

## Configuration

The server is configured via `config.yaml` (or the `AGEMEM_CONFIG` env var). Key settings that affect API behavior:

| Setting | Default | Effect |
|---|---|---|
| `server.host` | `0.0.0.0` | Bind address |
| `server.port` | `8010` | Listen port |
| `server.cors_origins` | `["*"]` | CORS allowed origins |
| `memory.stm_token_limit` | `6000` | Max tokens in short-term memory |
| `memory.enable_semantic_search` | `true` | Enable vector embeddings for LTM search |
| `tools.web` | `true` | Enable web fetch/write tools (search is `mcp__uwot__search_web`) |
| `tools.corpus` | `true` | Enable document corpus tools |
| `tools.browser` | `false` | Enable browser automation tools |
| `tools.introspection` | `true` | Enable LTM self-management tools |
| `tenants.enabled` | `true` | Enable multi-tenant endpoints |
| `tenants.dir` | `"tenants"` | Directory containing tenant configurations |
| `tenants.max_per_registry` | `50` | Max cached tenant orchestrators |

---

## OpenAPI Schema

A machine-readable OpenAPI 3.0 spec for the retrieval query endpoint is available at `api/v1/agemem_openapi.json`. The full API also auto-generates an interactive Swagger UI at `http://<host>:<port>/docs` when the server is running.
