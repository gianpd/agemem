# RFC: Multi-Tenant Organization Isolation

**Status:** Draft
**Author:** @agemem (AI collaborator)
**Date:** 2026-04-18
**Related:** `api/v1/tenant_chat.py`, `agents/orchestrator.py`, `tenants/tenant_registry.py`

---

## Problem

The current tenant system isolates by `tenant_id` only, creating a **single shared data space** for all customers consuming the same agent role. This prevents monetization as a B2B service where each business owner (organization) must have completely isolated LTM and corpus data.

### Current Architecture

```
Tenant = Agent role (system prompt, capabilities)

Path structure (current):
├── agent_memory/tenants/{tenant_id}/
│   ├── ltm_semantic.db        ← ALL orgs share this
│   ├── ltm_store.json         ← ALL orgs share this
│   └── stm_context.json       ← ALL orgs share this
├── corpus/tenants/{tenant_id}/  ← NOT IMPLEMENTED (path derivation missing)
```

### Concrete Failure

The `example-tenant` tenant has:
- Multiple business owners using the same "labor tracking" agent
- Each owner's private labor records stored in a **shared LTM**
- Agent retrieves ALL labor records across ALL owners when querying
- No way to isolate Owner A's data from Owner B's data

This violates:
1. **Data privacy** — Each org's labor data is exposed to other orgs
2. **Business model** — Cannot sell "private agent instances" to separate customers
3. **Security** — Cross-org data leakage is a compliance risk

---

## Proposed Architecture

Introduce **two-level isolation**:

```
Tenant   = Agent role (shared system prompt, shared tool capabilities)
Org      = Customer isolation (private LTM, private corpus, private STM)

Path structure (proposed):
├── agent_memory/tenants/{tenant_id}/{org_id}/
│   ├── ltm_semantic.db
│   ├── ltm_store.json
│   └── stm_context.json
├── corpus/tenants/{tenant_id}/{org_id}/
│   ├── documents/
│   └── metadata.json
```

### Conceptual Model

| Layer | Scope | Purpose | Shared? |
|-------|-------|---------|---------|
| Tenant | Global | Agent role definition (system prompt, tools) | Yes (same role for all customers) |
| Org | Tenant-specific | Customer data isolation | No (private per customer) |

**Analogy:** Tenant = SaaS product tier, Org = Individual customer account.

---

## Implementation

### 1. New API Header: `X-Agemem-Org-ID`

Extend the tenant endpoint headers:

```
X-Agemem-Tenant-ID: example-tenant   (agent role)
X-Agemem-Org-ID: acme-corp               (customer isolation)
```

Validation rules:
- Required for tenant endpoints (no default fallback)
- Alphanumeric, dash, underscore only
- Max 64 characters

### 2. Path Derivation Update

**tenant_registry.py** — `TenantConfig` removes `persist_dir` (now dynamic):

```python
@dataclass
class TenantConfig:
    tenant_id: str
    name: str
    system_prompt_path: Path
    # persist_dir removed — derived per-request from tenant_id + org_id
```

**tenant_chat.py** — `_get_tenant_orchestrator` derives paths:

```python
def _get_tenant_orchestrator(tenant_id: str, org_id: str):
    tenant_config = tenant_reg.get(tenant_id)

    # Dynamic per-org isolation
    persist_dir = Path(f"agent_memory/tenants/{tenant_id}/{org_id}")
    corpus_dir = Path(f"corpus/tenants/{tenant_id}/{org_id}")

    # Registry key includes org_id
    registry_key = f"{tenant_id}/{org_id}"

    orch = OrchestratorFactory.from_yaml(
        persist_dir=persist_dir,
        corpus_path=corpus_dir,  # NEW: explicit corpus path
    )
    # ... rest of initialization
```

### 3. Orchestrator Corpus Path Support

**orchestrator.py** — Accept explicit `corpus_path` parameter:

```python
def __init__(
    self,
    persist_dir: Path | None = None,
    corpus_path: Path | None = None,  # NEW: explicit override
    ...
):
    # If corpus_path provided, use it directly
    # Otherwise derive from persist_dir (existing user pattern)
    if corpus_path:
        self._corpus_path = corpus_path
    elif persist_dir and "users" in persist_dir.parts:
        # existing user derivation
        ...
```

### 4. Tenant Corpus Endpoints

Add to **tenant_chat.py**:

```python
@router.post("/corpus/upload")
async def tenant_corpus_upload(
    file: UploadFile,
    tenant_id: Header,
    org_id: Header,
):
    """Upload document to tenant+org isolated corpus."""

@router.post("/corpus/search")
def tenant_corpus_search(
    req: CorpusSearchRequest,
    tenant_id: Header,
    org_id: Header,
):
    """Search documents in tenant+org isolated corpus."""

@router.get("/corpus/documents")
def tenant_corpus_list(
    tenant_id: Header,
    org_id: Header,
):
    """List all documents in tenant+org isolated corpus."""
```

### 5. Tenant YAML Simplification

**tenants/example-tenant/tenant.yaml**:

```yaml
name: "Example Tenant - Labor Tracking"
system_prompt_path: "system-prompt.md"
# persist_dir removed — now derived per org
```

---

## Registry Key Change

The orchestrator registry (LRU cache) must key by `tenant_id/org_id`:

```python
# Current:
_registry_key = tenant_id

# Proposed:
_registry_key = f"{tenant_id}/{org_id}"
```

This ensures:
- Same tenant role, different org → different Orchestrator instance
- Different orgs get completely isolated memory stores

---

## Migration Path

### Phase 1: Add org_id support (backward compatible)

1. Add `X-Agemem-Org-ID` header (optional initially)
2. If missing, fall back to `tenant_id` as org_id (current behavior)
3. Add corpus endpoints with org isolation

### Phase 2: Enforce org_id (breaking change)

1. Make `X-Agemem-Org-ID` required
2. Remove fallback behavior
3. Migrate existing tenant data to `agent_memory/tenants/{tenant_id}/default/`

### Phase 3: Customer provisioning

1. Add tenant management API to create orgs under tenants
2. Add org-level reset/forget endpoints
3. Add usage tracking per org (future: billing hooks)

---

## Security Considerations

### Data Isolation Guarantee

Each request's data access is bounded by:

```
tenant_id + org_id → isolated directory tree
```

No cross-org queries possible because:
- LTM semantic search scoped to `ltm_semantic.db` in org's directory
- Corpus search scoped to `corpus/tenants/{tenant_id}/{org_id}`
- STM context scoped to org's `stm_context.json`

### Attack Surface

| Threat | Mitigation |
|--------|------------|
| Header spoofing | Validate both headers; reject malformed IDs |
| Path traversal | Restrict ID chars to alphanumeric, dash, underscore |
| Registry overflow | LRU eviction by `tenant_id/org_id` key (existing) |
| Concurrent access | Thread lock on registry (existing) |

---

## Files Changed

| File | Change |
|------|--------|
| `tenants/tenant_registry.py` | Remove `persist_dir` from TenantConfig |
| `api/v1/tenant_chat.py` | Add org_id validation, derive paths, add corpus endpoints |
| `api/v1/schemas.py` | Add CorpusSearchRequest, CorpusSearchResponse schemas |
| `api/v1/router.py` | Register new tenant corpus endpoints |
| `agents/orchestrator.py` | Accept explicit corpus_path parameter |
| `tools/corpus.py` | Ensure corpus_path is always set for tenant mode |

---

## Success Criteria

1. **Isolation verified:** Two orgs using same tenant cannot see each other's data
2. **Corpus works:** Upload/search/list documents per org works correctly
3. **Backward compatible:** Existing single-org usage continues working during migration
4. **Production ready:** External client can call endpoint with tenant_id + org_id and get isolated agent instance