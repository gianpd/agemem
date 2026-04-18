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

**Tool configuration:** Currently, all tenants share the same tool set from global `config.yaml`. There is no per-tenant tool override capability. A tenant that should only have document search capabilities cannot disable web search tools—it inherits whatever is configured globally.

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
| Tenant | Global | Agent role definition (system prompt, tools) | Partially (same role, configurable tools) |
| Org | Tenant-specific | Customer data isolation | No (private per customer) |

**Analogy:** Tenant = SaaS product tier, Org = Individual customer account.

### 6. Per-Tenant Tool Selection

Tenants can optionally override the global tool configuration. This enables different agent roles with different capabilities while sharing the same base infrastructure.

**Default behavior:** If no tenant-specific tool config exists, use global `config.yaml` tools.

**Override behavior:** Tenant config can enable/disable specific tool groups.

```yaml
# tenants/example-tenant/tenant.yaml
name: "Example Tenant - Labor Tracking"
system_prompt_path: "system-prompt.md"
tools:
  web_search: false      # Disable web access for this tenant
  browser: false
  corpus: true           # Enable document management
  introspection: true    # Enable LTM self-management
```

**Implementation in `tenant_chat.py`:**

```python
def _get_tenant_orchestrator(tenant_id: str, org_id: str):
    tenant_config = tenant_reg.get(tenant_id)
    global_cfg = load_yaml_config()

    # Merge tool configs: tenant override takes precedence
    tool_cfg = merge_tool_config(global_cfg.tools, tenant_config.tools)

    tools = resolve_tool_list(tool_cfg)

    orch = OrchestratorFactory.from_yaml(
        persist_dir=persist_dir,
        corpus_path=corpus_dir,
        tools_override=tools,  # NEW: explicit tool list
    )
    # ...
```

**Tool configuration merge logic (`core/yaml_config.py`):**

```python
def merge_tool_config(global_tools: dict, tenant_tools: dict | None) -> dict:
    """
    Merge global and tenant tool configurations.
    Tenant config takes precedence when specified.
    """
    if tenant_tools is None:
        return global_tools

    merged = global_tools.copy()
    for tool_name, enabled in tenant_tools.items():
        if tool_name in merged:
            merged[tool_name] = enabled
    return merged
```

**Tool groups available for configuration:**

| Tool Group | Tools Included | Default |
|------------|----------------|---------|
| `web_search` | `web_search`, `fetch_url` | `true` |
| `browser` | `browser_click`, `browser_scroll`, `browser_type`, `browser_navigate`, `browser_screenshot` | `false` |
| `corpus` | `list_documents`, `search_metadata`, `get_document`, `ingest_document` | `true` |
| `introspection` | `ltm_search`, `ltm_add`, `ltm_update`, `ltm_delete` | `true` |

**System prompt awareness:**

When tools are disabled, the system prompt should not reference them. The prompt registry loads `main-system.md` which contains tool instructions. Two approaches:

1. **Static prompt + tool filtering:** Keep the full system prompt; the agent simply won't have access to disabled tools. The model will not use what it cannot call.

2. **Dynamic prompt sections:** Conditionally include tool-specific instructions based on enabled tools. This reduces prompt size and avoids confusing the agent with unavailable capabilities.

Recommended: Start with approach 1 (simpler), migrate to 2 if prompt size becomes an issue.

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
| `tenants/tenant_registry.py` | Remove `persist_dir` from TenantConfig, add `tools` field |
| `api/v1/tenant_chat.py` | Add org_id validation, derive paths, add corpus endpoints, merge tool configs |
| `api/v1/schemas.py` | Add CorpusSearchRequest, CorpusSearchResponse schemas |
| `api/v1/router.py` | Register new tenant corpus endpoints |
| `agents/orchestrator.py` | Accept explicit corpus_path parameter, accept tools_override |
| `core/yaml_config.py` | Add `merge_tool_config()` function, update `resolve_tool_list()` |
| `tools/corpus.py` | Ensure corpus_path is always set for tenant mode |
| `config.yaml` | Document tool configuration options |

---

## Success Criteria

1. **Isolation verified:** Two orgs using same tenant cannot see each other's data
2. **Corpus works:** Upload/search/list documents per org works correctly
3. **Tool config works:** Tenant with disabled web_search cannot call web_search tool
4. **Backward compatible:** Existing single-org usage continues working during migration
5. **Production ready:** External client can call endpoint with tenant_id + org_id and get isolated agent instance with correct tool set