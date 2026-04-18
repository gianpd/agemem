# Multi-Tenant Custom Prompt Chat — Progress

**Date:** 2026-04-18
**Session:** Multi-tenant API endpoint with per-tenant system prompts and strict data isolation

---

## The Problem

All API consumers shared a single system prompt (`prompts/prompts/main-system.md`). There was no way for different organizations or applications to use Agemem with their own identity, instructions, or behavioral constraints — while still getting the full memory-augmented agent experience (STM, LTM, tool calling, corpus search).

Per-user isolation already existed (via `X-Agemem-User-ID` and `agent_memory/users/{user_id}`), but the system prompt was always the global default. This meant every client saw the same "You are AgeMem" identity regardless of who they were.

---

## What We Built

A new API surface at `/api/v1/tenant/chat` where:

- Each tenant is a directory on disk containing a `tenant.yaml` config and a custom system prompt file
- The endpoint resolves the tenant by `X-Agemem-Tenant-ID` header, loads their prompt, and runs the full Orchestrator turn cycle with isolated storage
- Every tenant gets independent STM, LTM, semantic vector DB, and corpus — zero shared mutable state

### Files Created

| File | Purpose |
|---|---|
| `tenants/__init__.py` | Package marker |
| `tenants/tenant_registry.py` | File-based tenant registry: scans `tenants/*/tenant.yaml`, resolves paths, loads prompts |
| `api/v1/tenant_chat.py` | FastAPI router with `/tenant/chat`, `/tenant/chat/status`, `/tenant/chat/clear`, `/tenant/chat/forget` |
| `tenants/_example/tenant.yaml` | Example tenant config |
| `tenants/_example/system-prompt.md` | Example system prompt |
| `tests/test_tenant_isolation.py` | 10 tests: registry loading, prompt resolution, STM/LTM isolation between tenants |

### Files Modified

| File | Change |
|---|---|
| `api/v1/router.py` | Wired `tenant_chat_router` into the v1 API |
| `config.yaml` | Added `tenants` section (`enabled`, `dir`, `max_per_registry`) |

---

## Problems Faced and Solved

### 1. How to inject a per-tenant system prompt without modifying core config

The system prompt lives in `AgememConfig.SYSTEM_PROMPT_HEADER`, which is a property reading from a global singleton prompt registry. Making that registry tenant-aware would couple the prompt system to the API layer.

**Solution:** Post-creation prompt swap. After `OrchestratorFactory.from_yaml()` builds the Orchestrator with its default prompt, we call `orch._stm.update_pinned_system_message(tenant_prompt)`. This uses an existing STM method, requires zero changes to core config or prompt registry, and keeps tenant logic entirely in the API layer.

### 2. How to store tenant configuration without introducing a database

A central `tenants.yaml` file would grow unboundedly and complicate add/remove operations.

**Solution:** One directory per tenant under `tenants/`. Each directory contains a `tenant.yaml` and the tenant's system prompt file. Adding a tenant is a filesystem operation (`mkdir tenants/new-client && write config + prompt`). Removing a tenant is `rm -rf tenants/old-client`. No parsing of a growing central file, no database dependency.

### 3. How to maintain strict data isolation

Orchestrators hold references to STM, LTM, and semantic DB objects in memory. A shared instance would leak data between tenants.

**Solution:** Each tenant gets a completely separate `persist_dir` (`agent_memory/tenants/{tenant_id}`), which means separate STM JSON, LTM JSON, semantic SQLite DB, and corpus directory. The Orchestrator instances are held in a per-tenant LRU registry keyed by tenant ID. No tenant can access another tenant's instance.

---

## Decisions Made

### 1. Separate endpoint instead of extending `/chat`

The existing `/chat` uses `X-Agemem-User-ID` and the global system prompt. Mixing tenant logic into it would require conditional branching on every request. A separate endpoint (`/tenant/chat`) is cleaner, follows the existing pattern (quick_chat is already separate from chat), and makes the contract explicit.

### 2. Header-only authentication (no per-tenant API keys)

Tenant identification via `X-Agemem-Tenant-ID` header only. No application-level API key validation. The assumption is that a gateway, reverse proxy, or service mesh handles authentication and authorization before requests reach Agemem. This keeps the implementation simple and matches the existing `X-Agemem-User-ID` pattern.

### 3. LRU eviction with 50-tenant cap

Same pattern as the existing user-level chat endpoint. At capacity, the oldest inactive tenant's Orchestrator is evicted from memory. LTM and STM remain on disk — the next request for that tenant recreates the Orchestrator from persisted state and re-injects the tenant's system prompt.

### 4. Underscore-prefixed directories are ignored

Directories starting with `_` under `tenants/` are skipped by the registry. This makes `_example/`, `_template/`, etc. safe to keep as reference without being exposed as active tenants.

### 5. Reuse existing schemas

The tenant chat endpoint uses the same `ChatRequest`, `ChatResponse`, `Diagnostics`, and `StatusResponse` schemas from `api/v1/schemas.py`. No new request/response types needed — the schemas are already generic.

---

## How the System Works

### Request flow

```
POST /api/v1/tenant/chat
Header: X-Agemem-Tenant-ID: acme-corp
Body: {"message": "What is our refund policy?"}
```

1. **Validation:** Tenant ID is validated (alphanumeric, dash, underscore only; required)
2. **Lookup:** `TenantRegistry` scans `tenants/acme-corp/tenant.yaml`, resolves the system prompt path and persist directory
3. **Orchestrator resolution:** LRU registry checks if an Orchestrator already exists for `acme-corp`. If not, creates one via `OrchestratorFactory.from_yaml(persist_dir=agent_memory/tenants/acme-corp)`, then swaps the pinned system message with the tenant's custom prompt
4. **Chat cycle:** Full turn lifecycle runs — STM force_fit, LTM retrieval, corpus injection, tool calls, learning scorer, memory agent
5. **Response:** Returns the assistant's text plus diagnostics (STM stats, LTM count, tool calls, memory ops, latency)

### Tenant directory structure

```
tenants/
  acme-corp/
    tenant.yaml          # Required: name, system_prompt_path, optional persist_dir
    system-prompt.md     # Custom system prompt (referenced by tenant.yaml)
  beta-inc/
    tenant.yaml
    system-prompt.md
```

### Tenant YAML format

```yaml
name: "Acme Corporation"                       # Human-readable name
system_prompt_path: "system-prompt.md"          # Relative to tenant directory
persist_dir: null                               # null → agent_memory/tenants/{tenant_id}
```

### Data isolation

```
agent_memory/tenants/
  acme-corp/
    stm_context.json          # Acme's short-term memory
    ltm_store.json            # Acme's long-term memory
    ltm_semantic.db           # Acme's vector index
  beta-inc/
    stm_context.json          # Beta's — completely separate
    ltm_store.json
    ltm_semantic.db

corpus/tenants/
  acme-corp/                  # Acme's document corpus
  beta-inc/                   # Beta's — completely separate
```

### Available endpoints

| Method | Path | Purpose |
|---|---|---|
| POST | `/api/v1/tenant/chat` | Send a message to the tenant's Orchestrator |
| GET | `/api/v1/tenant/chat/status` | Check if an active session exists for the tenant |
| POST | `/api/v1/tenant/chat/clear` | Reset STM (clears conversation, retains LTM). Re-injects tenant system prompt. |
| POST | `/api/v1/tenant/chat/forget` | Wipe all LTM entries for the tenant |

---

## How External Clients Must Use This Endpoint

### Prerequisites

The tenant must be configured on the server before clients can connect. This means:
1. A directory exists at `tenants/{tenant-id}/`
2. It contains a valid `tenant.yaml`
3. The system prompt file referenced in `tenant.yaml` exists

### Sending a message

```bash
curl -X POST http://localhost:8010/api/v1/tenant/chat \
  -H "Content-Type: application/json" \
  -H "X-Agemem-Tenant-ID: acme-corp" \
  -d '{"message": "What is our refund policy?"}'
```

The header is **required**. Omitting it returns `401`. Invalid characters return `400`. Unknown tenant IDs return `404` with the list of available tenants.

### Response format

```json
{
  "response": "Based on our records, the refund policy is...",
  "diagnostics": {
    "turn": 1,
    "stm_tokens": 420,
    "stm_utilisation": 0.07,
    "stm_messages": 3,
    "ltm_entries": 0,
    "tool_calls": [],
    "memory_ops": [],
    "learning_score": null,
    "latency_ms": 3200.5
  }
}
```

### Multi-turn conversations

The endpoint is stateful. The server holds the Orchestrator in memory between requests. Send follow-up messages with the same `X-Agemem-Tenant-ID` to continue the conversation. STM accumulates context, LTM builds up over time, and tools remain available.

### Resetting conversation without losing memory

```
POST /api/v1/tenant/chat/clear
X-Agemem-Tenant-ID: acme-corp
```

This clears the short-term conversation context but retains long-term memory. The tenant's custom system prompt is re-injected automatically. Use this between distinct conversation topics.

### Wiping all memory

```
POST /api/v1/tenant/chat/forget
X-Agemem-Tenant-ID: acme-corp
```

Permanently deletes all long-term memory entries for the tenant. STM is unaffected. Use this for data cleanup or when a tenant requests data deletion.

### Checking session status

```
GET /api/v1/tenant/chat/status
X-Agemem-Tenant-ID: acme-corp
```

Returns whether an active session exists and current memory stats. Useful for health checks or debugging.

### Error codes

| Status | Meaning |
|---|---|
| `400` | Invalid tenant ID format (must be alphanumeric, dash, or underscore) |
| `401` | Missing `X-Agemem-Tenant-ID` header |
| `404` | Tenant not found (response body lists available tenants) |
| `500` | Tenant system prompt file missing on server |

### Adding a new tenant

No server restart required. Create the directory and files:

```bash
mkdir -p tenants/new-client
cat > tenants/new-client/tenant.yaml << 'EOF'
name: "New Client"
system_prompt_path: "system-prompt.md"
EOF

cat > tenants/new-client/system-prompt.md << 'EOF'
You are the assistant for New Client. Follow their specific guidelines.
EOF
```

The tenant registry lazy-loads on first request. Alternatively, call any tenant endpoint to trigger the load.

---

## Test Results

- **10 new tests** — all passing
- **554 existing tests** — no regressions (3 pre-existing failures in unrelated corpus search query expansion tests)
- Tests cover: registry loading, config resolution, default persist_dir, missing tenant errors, missing prompt file errors, underscore-prefix skipping, reload behavior, separate persist dirs per tenant, different system prompts per tenant, STM/LTM data isolation
