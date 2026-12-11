# AGENTS.md — AgeMem Agent Quick-Reference

> **This is the agent context file.** It distills what an AI coding agent needs to know
> before modifying this codebase. For full detail, see `CLAUDE.md`.
> For human-facing docs, see `README.md`.
> For an evidence-based audit of every reference below (with observed source line numbers
> and known doc-drift items), see `docs/agemem_codebase.md`.

## Critical Invariants (DO NOT BREAK)

1. **Overflow guard**: `force_fit()` runs at turn start, before every main LLM call (tool loop included), and after the assistant response (T20, T24)
2. **Pinned messages**: Only the pinned system prompt is immortal. High-similarity LTM entries are pinned for normal FILTER but remain eligible for SUMMARY/hard-drop under pressure (T23)
3. **Orchestrator is the sole writer**: All LTM/STM mutations go through `agents/orchestrator.py`. Rules and agents return decisions, not mutations.
4. **System rules are pure functions**: No LLM calls, no side effects in `triggers/system_rules.py`
5. **Every memory op returns `MemoryOpResult`** — preserve this contract
6. **LTM deduplication**: Cosine similarity (semantic) or Jaccard overlap (fallback)
7. **Graceful degradation**: Semantic search → overlap fallback. Learning scorer → main LLM fallback. MemoryAgent failures are caught and logged.
8. **All tests are offline**: No LLM calls, no network. Mock `LLMClient`.

## Agent Behavioral Principles (Karpathy Guidelines)

These govern *how* you work on this codebase. Violating them creates rework.

### 1. Think Before Coding
- **State assumptions explicitly.** If the code or request is ambiguous, surface the ambiguity — don't guess silently.
- **If multiple interpretations exist, present them.** Don't pick one and hope.
- **Push back when warranted.** If a simpler approach exists, say so.
- **If confused, stop and ask.** Don't hide confusion behind code.

### 2. Simplicity First
- **No features beyond what was asked.** No "might need this later" code.
- **No abstractions for single-use code.** If it's called from one place, inline it.
- **No configurability that wasn't requested.** YAGNI.
- **If you write 200 lines and it could be 50, rewrite it.**
- **All tests are offline** — this is non-negotiable. Never add tests that require LLM calls or network.

### 3. Surgical Changes
- **Touch only what you must.** Don't "improve" adjacent code, comments, or formatting.
- **Match existing style**, even if you'd do it differently.
- **If you notice unrelated dead code, mention it — don't delete it.**
- **Remove only imports/variables/functions that YOUR changes made unused.**
- **Test**: Every changed line should trace directly to the user's request.

### 4. Goal-Driven Execution
- **Define success criteria before coding.** "Fix the bug" → "Write a test that reproduces it, then make it pass."
- **For multi-step tasks, state a brief plan with verification gates:**
  ```
  1. [Step] → verify: [check]
  2. [Step] → verify: [check]
  ```
- **Strong criteria let you loop independently.** Weak criteria ("make it work") require constant clarification.
- **Run tests after every change** (`python -m unittest tests.test_agemem -v`). If something breaks, fix it before continuing.

## Architecture (Compressed)

```
User Input → Orchestrator.chat()
    ├── STM.force_fit()              # pre-turn guard
    ├── LTM.search()                 # semantic/overlap retrieval
    ├── Tool Loop (repeat until response):
    │   ├── STM.force_fit()           # pre-LLM guard
    │   ├── LLM call
    │   ├── ToolExecutor.execute()    # 17 tools, 4 categories
    │   └── LoopGuard dedup check
    ├── STM.force_fit()              # post-turn guard
    └── Background:
        ├── LearningScorer.collect()  # 0-1 self-assessment
        └── MemoryTriggerEngine.process_turn()
            ├── SystemRules.evaluate() # R1-R5 deterministic
            └── MemoryAgent.review()  # LLM-driven decisions
```

## Layer Discipline

| Layer | Module | Behavior | Can mutate? |
|-------|--------|----------|-------------|
| Deterministic | `triggers/system_rules.py` | Threshold checks, no LLM | No |
| LLM-driven | `agents/memory_agent.py` | Qualitative decisions | No |
| Self-assessment | `agents/learning_scorer.py` | 0-1 scoring | No |
| Execution | `agents/orchestrator.py` | Coordinates all layers | **Yes (only writer)** |

## Data Contracts

All in `core/types.py`. Add fields at the end to avoid breaking serialized data.

- `MemoryEntry`: content, entry_id (SHA1), learning_score, similarity_score, tags, source_turn
- `ContextMessage`: role, content, is_pinned, relevance_score, tool_call_id, tool_calls
- `LearningFeedback`: score (0-1), rationale, affected_content
- `MemoryOpResult`: op, success, trigger, detail, entries_affected
- `Skill`: skill_id, trigger_keywords, hint_message, priority

## Thresholds (all in `core/config.py` `AgememConfig`)

| Parameter | Default | Behavior |
|-----------|---------|----------|
| `STM_TOKEN_LIMIT` | 9000 | Hard context ceiling |
| `STM_WARNING_THRESHOLD` | 0.75 | SUMMARY fires |
| `STM_CRITICAL_THRESHOLD` | 0.90 | FILTER + hard-drop |
| `LTM_PROMOTE_THRESHOLD` | 0.65 | Learning score → ADD |
| `LTM_DEDUP_THRESHOLD` | 0.92 | Semantic dedup (cosine) |
| `LTM_DEDUP_OVERLAP_THRESHOLD` | 0.70 | Overlap-only dedup (Jaccard) |
| `TRIGGER_EVERY_N_TURNS` | 5 | MemoryAgent review cadence |
| `LEARNING_SCORE_THRESHOLD_IMMEDIATE` | 0.8 | Skip cadence, promote now |
| `STM_MEMORY_PIN_THRESHOLD` | 0.75 | Pin LTM entries in STM |
| `STM_EVICT_THRESHOLD` | 0.30 | FILTER candidate cutoff |

## File Convention Rules

| File | Rule |
|------|------|
| `core/types.py` | Add dataclass fields at the end |
| `core/config.py` | Every threshold must have a docstring explaining its behavioral effect |
| `memory/ltm_store.py` | Semantic changes must include overlap fallback path |
| `triggers/system_rules.py` | Pure functions only — no LLM calls, no side effects |
| `tenants/` | Directories starting with `_` are skipped by registry |

## Common Patterns

**Adding a threshold**: `AgememConfig` field → reference via `self._config.NEW_THRESHOLD` → test with boundary values

**Adding a memory operation**: `MemoryOp` enum → implement in STM/LTM → return `MemoryOpResult` → wire through `MemoryTriggerEngine` if needed

**Modifying retrieval scoring**: Keep semantic and overlap paths behaviorally aligned → T04 verifies ranking

**Adding an MCP server**: edit `mcp_servers/catalog.yaml` (operator-reviewed tools; model names are `mcp__<server>__<tool>`), set the credential env named by `auth.env` (uwot → `UWOT_MCP_TOKEN`), keep `mcp.enabled: true` in `config.yaml`. Tool descriptions and schemas are never taken from the server's `tools/list`.

**Exposing a new tool from the AgeMem MCP server**: implement a `ToolProvider` with a `ToolSpec` JSON schema and return a `ToolResult`, then register it in `mcp_server/factory.py` (or pass `extra_providers`). HTTP mounting is gated by `mcp.server.enabled`; stdio is `python -m mcp_server`. Providers depend on `mcp_server/ports.py` protocols, never on transports. See `docs/mcp_server.md`.

## Testing

```bash
# Core suite (offline, no LLM)
python -m unittest tests.test_agemem -v

# MCP server/client (offline, no network)
pytest tests/test_mcp_server.py tests/test_mcp_client.py -q

# Full suite
pytest tests/ -v

# Critical regression
python -m unittest tests.test_agemem.TestOrchestrator.test_T20_double_overflow_guard -v

# Live MCP e2e (network + UWOT_MCP_TOKEN; NOT part of the offline suite)
.venv/bin/python scripts/e2e_mcp_uwot.py
```

Key tests: T20 (double-boundary overflow), T19 (LTM promotion), T13-T15 (system rules).
