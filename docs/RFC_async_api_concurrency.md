# RFC: API Concurrency Improvements

**RFC ID**: RFC-async-api-concurrency
**Status**: Draft
**Author**: Claude Code
**Date**: 2026-04-27
**Target**: AgeMem API (`api/v1/tenant_chat.py`)

---

## Abstract

The AgeMem API currently handles concurrent chat requests through a default thread pool executor and a global `threading.Lock`. This RFC proposes a measured, profile-first approach to improving concurrency: start with the simplest change that could work, measure it, and only escalate if the data demands it.

---

## Problem Statement

### Current Bottlenecks (code-verified)

Three bottlenecks constrain concurrent request handling:

**Bottleneck 1 — Default thread pool** (`api/v1/tenant_chat.py:174`)

```python
response_text = await loop.run_in_executor(
    None, lambda: orch.chat(req.message, req.images)
)
```

Passing `None` uses the default `ThreadPoolExecutor`, which Python creates lazily with `min(32, os.cpu_count() + 4)` workers. On a typical 8-core machine that's 12 workers. Every concurrent request occupies one worker for the full duration of the LLM call (typically 1-30 seconds). Once the pool is exhausted, additional requests queue.

**Bottleneck 2 — Global lock during orchestrator creation** (`api/v1/tenant_chat.py:61,114`)

```python
_registry_lock = threading.Lock()

with _registry_lock:
    # ... orchestrator lookup or creation (100-500ms for cold start)
```

The lock is held during orchestrator construction, which involves YAML parsing, LLM client setup, LTM store initialization, and system prompt loading. While held, all other requests — even for different tenants — block. This lock is necessary for LRU registry integrity, but its scope is wider than needed.

**Bottleneck 3 — Sync OpenAI SDK** (`agents/llm_client.py:365`)

```python
response = self._client.chat.completions.create(**kwargs)
```

The OpenAI SDK call is synchronous, blocking the thread for the full network round-trip.

### What We Don't Know Yet

- Actual RPS under load (no measurements exist)
- P50/P95 latency at various concurrency levels
- Whether lock contention or thread pool exhaustion dominates at target load
- How much time orchestrator creation actually takes (100-500ms is an estimate)

---

## Proposed Solution: Profile, Then Fix the Cheapest Thing First

### Phase 0 — Measure (1 day)

Before changing any code, establish baselines. Write a 30-line load test using `aiohttp` that fires N concurrent requests at the API and records latency percentiles and success rates. Run at N = 5, 10, 25, 50, 100.

Only proceed to Phase 1 if the numbers show we need it.

### Phase 1 — Custom Thread Pool (1 file, ~5 lines changed)

Replace the default executor with a sized pool:

```python
# api/v1/tenant_chat.py — near module level
import concurrent.futures
_chat_executor = concurrent.futures.ThreadPoolExecutor(max_workers=50)
```

Then at line 175:

```python
response_text = await loop.run_in_executor(
    _chat_executor, lambda: orch.chat(req.message, req.images)
)
```

This is the simplest possible intervention. Python threads are fine for I/O-bound work — they block on network I/O the same way asyncio coroutines do, just with higher memory overhead (~8MB per thread vs ~KB per coroutine). At 50 concurrent requests, that's 400MB — acceptable for a server process.

Also narrow the registry lock scope: move orchestrator construction outside the lock using a double-checked pattern:

```python
async def _get_tenant_orchestrator(tenant_id: str, org_id: str):
    registry_key = f"{tenant_id}/{org_id}"

    # Fast path: no lock needed for dict get if we accept benign race
    orch = _orch_registry.get(registry_key)
    if orch is not None:
        with _registry_lock:
            if registry_key in _orch_registry:
                _orch_registry.move_to_end(registry_key)
                return _orch_registry[registry_key]
        # Lost the race — fall through to creation path

    # Build orchestrator OUTSIDE the lock
    orch = _build_orchestrator(tenant_id, org_id)  # expensive, no lock held

    with _registry_lock:
        if registry_key in _orch_registry:
            # Another request built it while we were working; use theirs
            _orch_registry.move_to_end(registry_key)
            return _orch_registry[registry_key]
        if len(_orch_registry) >= _MAX_REGISTRY:
            _orch_registry.popitem(last=False)
        _orch_registry[registry_key] = orch
        return orch
```

This lets concurrent cold-start requests for different tenants proceed in parallel.

### Phase 2 — Measure Again (1 day)

Re-run the same load test. Compare RPS, P50, P95 against Phase 0 baselines. If the numbers meet the target (50+ RPS, P95 < 2s), stop. No further phases needed.

### Phase 3 — Async LLM Client (only if Phase 1-2 data demands it)

If the thread pool and lock changes aren't enough, the next cheapest intervention is making only the LLM client async — not the orchestrator, not the tool executor, not the factory.

**New file**: `agents/async_llm_client.py` (~100 lines)

```python
from openai import AsyncOpenAI

class AsyncLLMClient:
    def __init__(self, client: AsyncOpenAI, default_model: str, ...):
        self._client = client

    async def chat(self, messages, model=None, max_tokens=1024, ...) -> str:
        for attempt in range(retries + 1):
            try:
                response = await self._client.chat.completions.create(**kwargs)
                # ... same response handling as sync LLMClient
            except Exception as exc:
                await asyncio.sleep(1.5 ** attempt)
```

**Modified file**: `api/v1/tenant_chat.py` — call the async LLM client directly from the async endpoint, while the orchestrator continues to run via `asyncio.to_thread()` for its STM/LTM operations. This eliminates the thread pool bottleneck for the dominant cost (network I/O) without duplicating the orchestrator.

**What we do NOT do**:
- No `AsyncOrchestrator` — keep `Orchestrator` as the single implementation
- No `async_factory.py` — add a classmethod to the existing factory if needed
- No `AsyncToolExecutor` — tools run in the orchestrator thread, which is fine
- No `AsyncResponseHandler` — same
- No `AGEMEM_ASYNC_MODE` env var — no feature flags for speculative paths

### Phase 4 — Connection Pooling (if Phase 3 deployed)

Configure `httpx.AsyncClient` with connection pooling for the async LLM client:

```python
http_client = httpx.AsyncClient(
    limits=httpx.Limits(max_connections=100, max_keepalive_connections=20),
    timeout=httpx.Timeout(300.0, connect=30.0),
)
```

This avoids TCP handshake overhead for repeated calls.

---

## What We Keep

The synchronous `Orchestrator`, `LLMClient`, and REPL entry point remain unchanged regardless of which phase we stop at. The REPL is single-user, single-threaded — it doesn't benefit from async and shouldn't pay the complexity cost.

---

## Thread Safety

**STM**: No locks needed. `Orchestrator.chat()` is the sole writer and `asyncio.to_thread()` serializes access per orchestrator instance.

**LTM**: `threading.RLock()` already in place. Works correctly with `asyncio.to_thread()` since it uses real threads. No changes needed.

**Registry**: The double-checked pattern accepts a benign race during cold starts (two requests for the same tenant might both build an orchestrator; one wins, the other is discarded). This is safe because orchestrator construction has no side effects beyond memory allocation.

---

## Success Criteria

| Criterion | How Verified |
|-----------|-------------|
| Phase 0 baselines recorded | Load test output at 5 concurrency levels |
| Phase 1 improves RPS | Same load test, compare RPS and latency |
| P95 latency < 2s at 50 RPS (if target is validated by Phase 0) | Load test |
| Existing test suite passes | `pytest tests/` |
| REPL unchanged | Manual smoke test: `uv run main.py` |
| Rollback trivial | Revert the thread pool size and lock change (no data migration) |

Phases 3-4 only proceed if Phase 1-2 data shows they're needed.

---

## Risks

| Risk | Mitigation |
|------|------------|
| Thread pool memory (50 threads × 8MB ≈ 400MB) | Acceptable for a server process; reduce to 30 if memory-constrained |
| Benign race in double-checked lock | Wastes one orchestrator construction on cold start; orchestrator init is side-effect-free |
| Phase 1 not enough | Data from Phase 2 tells us whether to proceed to Phase 3 |

---

## References

- `agents/orchestrator.py` — turn lifecycle, post-turn thread spawn (line 805), join gating (line 406)
- `api/v1/tenant_chat.py` — registry lock (line 61), executor call (line 174)
- `agents/llm_client.py` — sync OpenAI SDK call (line 365)
- `core/factory.py` — OrchestratorFactory entry points
