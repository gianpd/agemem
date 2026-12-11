# CLAUDE.md — AgeMem

## What This Is

AgeMem is an inference-only, privacy-first memory management system for LLM agents. It provides unified long-term (LTM) and short-term (STM) memory via a three-layer hybrid control architecture: deterministic system rules, an LLM-driven memory agent, and self-assessed learning feedback.

**Core thesis**: 500 perfectly curated memories on a 9B model outperform 10,000 uncurated RAG chunks on a 70B model.

## Architecture

```
User Input
    |
    v
Orchestrator.chat()                    agents/orchestrator.py (~1545 lines)
    |
    +--> STM.force_fit()               pre-turn overflow guard
    +--> LTM.search(query)             semantic or overlap retrieval
    +--> SkillManager.detect_skills()  keyword-based skill injection
    |
    +--> Tool Loop:
    |     +--> LLM call (OpenAI-compatible)
    |     +--> ToolExecutor.execute()   17 tools, 4 categories
    |     +--> ToolResult -> STM
    |     +--> LoopGuard dedup check
    |     +--> Repeat until final response
    |
    +--> STM.force_fit()               post-turn overflow guard
    |
    +--> Background:
          +--> LearningScorer.collect()     0-1 self-assessment
          +--> MemoryTriggerEngine.process_turn()
                +--> SystemRules.evaluate()  R1-R5 deterministic
                +--> MemoryAgent.review()    LLM-driven decisions
                +--> Execute ops: FILTER, SUMMARY, ADD, UPDATE, DELETE
```

### Three-Layer Control

1. **System Rules** (`triggers/system_rules.py`): Deterministic, zero LLM cost.
   - R1: `utilisation >= 75%` -> SUMMARY
   - R2: `utilisation >= 90%` -> FILTER + SUMMARY
   - R3: Every N turns -> MemoryAgent review
   - R4: `learning_score >= 0.8` -> immediate LTM promotion
   - R5: Relevance decay tagging

2. **Memory Agent** (`agents/memory_agent.py`): LLM-driven qualitative decisions. Decides what merits LTM storage, scores context relevance, generates summaries.

3. **Learning Scorer** (`agents/learning_scorer.py`): Agent self-rates 0-1 how much it "learned" each turn. Drives LTM promotion via `LTM_PROMOTE_THRESHOLD`.

### The Orchestrator Is the Only Writer

All mutations to LTM and STM go through `Orchestrator`. Every other component (rules, agents, triggers) returns decisions or data. The `MemoryTriggerEngine` wraps rules + agent + execution into a single `process_turn()` call, but it still operates on stores injected by the Orchestrator.

## Key Modules

| Module | Responsibility |
|--------|---------------|
| `core/config.py` | `AgememConfig` dataclass — all thresholds, no hardcoded magic numbers |
| `core/types.py` | Data contracts: `MemoryEntry`, `ContextMessage`, `LearningFeedback`, `MemoryOpResult` |
| `core/factory.py` | `OrchestratorFactory` — three entry points (REPL, YAML config, tests) |
| `memory/stm_context.py` | Active context window: FILTER, SUMMARY, RETRIEVE, force_fit |
| `memory/ltm_store.py` | Persistent store: ADD, UPDATE, DELETE, SEARCH (semantic + overlap fallback) |
| `memory/vector_index.py` | sqlite-vec wrapper for semantic search |
| `memory/context_retrieval.py` | Context-aware retrieval (weighted multi-turn embedding) |
| `memory/ltm_introspection.py` | 5-tier agent self-management toolkit (drift, confidence, persistence) |
| `triggers/system_rules.py` | Pure function rule engine (R1-R5), no LLM calls, no side effects |
| `triggers/memory_trigger_engine.py` | Deep module: rules + agent + execution in one `process_turn()` call |
| `agents/orchestrator.py` | Turn lifecycle coordinator — the only place that writes to LTM/STM |
| `agents/tool_executor.py` | Deep module: 17 built-in tools across 4 categories (EXTERNAL, CORPUS, INTROSPECTION, PERSISTENCE) + MCP catalog dispatch |
| `tools/mcp_client.py` | MCP client over Streamable HTTP; operator catalog in `mcp_servers/catalog.yaml` (`mcp__<server>__<tool>`) |
| `agents/llm_client.py` | OpenAI-compatible LLM wrapper |
| `agents/response_handler.py` | Enhanced error recovery and validation |
| `core/llm_factory.py` | LLMClient factory with OpenRouter/Ollama/llama.cpp detection |
| `core/tracing.py` | OpenTelemetry tracing for observability |
| `memory/embedding.py` | Embedding model wrapper (sentence-transformers) |
| `memory/retrieval.py` | Retrieval pipeline abstraction (semantic + overlap) |
| `memory/ltm_introspection.py` | 5-tier agent self-management toolkit (drift, confidence, persistence) |
| `memory/ltm_introspection_tools.py` | Tool implementations for introspection (assess, validate, force) |
| `memory/ltm_introspection_types.py` | Type contracts for introspection operations |
| `tools/email_tools.py` | Email tools: read_inbox, send_email, reply_to_email |
| `tools/browser_tools.py` | Browser automation tools (Playwright CDP) |
| `tools/corpus.py` | Corpus management tools: list, search, grep, read |
| `tools/query_expansion.py` | LLM-based query expansion for LTM retrieval |
| `skills/manager.py` | Keyword-triggered skill detection and hint injection |
| `prompts/` | YAML frontmatter prompt registry with versioning |
| `tenants/` | Multi-tenant system with file-based registry |
| `tgbot/` | Telegram bot interface (polling-based, same Orchestrator) |
| `api/` | FastAPI REST API with tenant isolation |

## Entry Points

| Entry Point | How to Run | What It Does |
|-------------|-----------|--------------|
| `main.py` | `uv run main.py` or `agemem` | Interactive REPL with `/help`, `/tools`, `/memory`, `/stats` |
| `api/app.py` | `agemem-api` or `./start_server.sh` | FastAPI server on port 8010 |
| `tgbot/bot.py` | `agemem-tgbot` | Telegram bot (polling-based, same Orchestrator) |
| `core/factory.py` | Used by all above | `OrchestratorFactory.build()` / `.from_yaml()` / `.from_config()` |

## Configuration Hierarchy

Priority (highest wins): YAML explicit values > environment variables > `AgememConfig` defaults.

### Key Thresholds (all in `core/config.py`)

| Parameter | Default | Effect |
|-----------|---------|--------|
| `STM_TOKEN_LIMIT` | 9000 | Hard context ceiling |
| `STM_WARNING_THRESHOLD` | 0.75 | SUMMARY fires above this |
| `STM_CRITICAL_THRESHOLD` | 0.90 | FILTER + hard-drop above this |
| `LTM_PROMOTE_THRESHOLD` | 0.65 | Learning score -> LTM ADD |
| `LTM_DEDUP_THRESHOLD` | 0.92 | Cosine similarity for semantic dedup |
| `TRIGGER_EVERY_N_TURNS` | 5 | MemoryAgent review cadence |
| `LEARNING_SCORE_THRESHOLD_IMMEDIATE` | 0.8 | Skip cadence, promote immediately |
| `STM_MEMORY_PIN_THRESHOLD` | 0.75 | LTM entries pinned if similarity >= this |
| `STM_EVICT_THRESHOLD` | 0.30 | relevance_score <= this → FILTER candidate |
| `CONTEXT_WINDOW_SIZE` | 3 | Recent turns in context-aware retrieval window |
| `CONTEXT_MIN_SIMILARITY_THRESHOLD` | 0.65 | Min similarity to include in context-aware retrieval |
| `LTM_DEDUP_OVERLAP_THRESHOLD` | 0.7 | Jaccard threshold for overlap-only dedup |
| `SEMANTIC_RETRIEVAL_MULTIPLIER` | 3 | Broad-pass multiplier before re-ranking |
| `DRIFT_LOW_THRESHOLD` / `DRIFT_MEDIUM_THRESHOLD` | 0.3 / 0.7 | Topic drift thresholds for introspection |
| `CONFIDENCE_HIGH_THRESHOLD` / `CONFIDENCE_LOW_THRESHOLD` | 0.8 / 0.5 | Confidence thresholds for retrieval decisions |

### Config Sources

- `config.yaml`: API server config, LLM endpoints, tool flags, tenant settings
- `core/config.py`: All `AgememConfig` thresholds with docstrings
- `.env`: API keys, model overrides (gitignored)
- `tenants/*/tenant.yaml`: Per-tenant system prompt and tool overrides

## Multi-Tenant System

```
tenants/
  _example/              # Skipped (underscore prefix)
    tenant.yaml          # name, system_prompt_path, tools
    system-prompt.md
  mvp-workflow/
    tenant.yaml
    system-prompt.md

agent_memory/tenants/{tenant_id}/{org_id}/   # Isolated LTM + STM
corpus/tenants/{tenant_id}/{org_id}/          # Isolated documents
```

- Tenant = agent role (shared system prompt, configurable tools)
- Org = customer isolation (private LTM, private corpus, private STM)
- Headers: `X-Agemem-Tenant-ID` (required), `X-Agemem-Org-ID` (optional, defaults to tenant_id)
- LRU registry caps at 50 concurrent orchestrators

## LTM Retrieval Pipeline

```
User query
    v
ContextAwareRetriever (weighted multi-turn embedding)
    v
Stage 1: Broad-pass semantic search (sqlite-vec, top_k * SEMANTIC_RETRIEVAL_MULTIPLIER)
    v
Stage 2: Recency-decay re-ranking
    final_score = 0.6 * semantic_similarity
                + 0.25 * recency_decay
                + 0.15 * learning_score
    v
Dedup check: cosine (semantic) or Jaccard (fallback)
    v
Inject into STM (pinned if similarity >= STM_MEMORY_PIN_THRESHOLD)
```

Fallback path when semantic search is disabled: token-overlap search with Jaccard similarity.

## Tool System

17 tools across 4 categories:

- **EXTERNAL** (4): `fetch_url`, `write_file`, `read_file`, `list_files`
- **CORPUS** (5): `list_documents`, `search_metadata`, `grep_corpus`, `read_document`, `read_lines`
- **INTROSPECTION** (5): `assess_conversation_drift`, `self_assess_confidence`, `validate_ltm_relevance`, `force_memory_persistence`, `validate_memory_commit`
- **BROWSER** (2): `browser_navigate`, `browser_screenshot`

MCP catalog tools are opt-in (`mcp.enabled` in `config.yaml`, catalog in `mcp_servers/catalog.yaml`): currently `mcp__uwot__search_web` and `mcp__uwot__scrape_url`. Descriptions and schemas come from the committed catalog, never from the server's `tools/list`.

ToolExecutor is a deep module: inject STM, LTM, LLM, config at construction; call `execute()` and get a `ToolResult`. LoopGuard prevents duplicate tool calls within a turn.

## Critical Invariants

1. **Overflow guard**: `force_fit()` runs at turn start, before every main LLM call (tool loop included), and after the assistant response (T20, T24)
2. **Pinned messages**: Only the pinned system prompt is immortal. High-similarity LTM entries are pinned for normal FILTER but remain eligible for SUMMARY/hard-drop under pressure (T23)
3. **LTM deduplication**: Cosine similarity (semantic) or Jaccard overlap (fallback), both configurable
4. **Thread safety**: LTMStore uses `threading.RLock()`; Orchestrator state is single-threaded per instance
5. **Persistence**: LTM writes on every mutation; STM writes after every turn
6. **Orchestrator is the sole writer**: All LTM/STM mutations go through the Orchestrator. Rules and agents return decisions, not mutations.
7. **System rules are pure functions**: No LLM calls, no side effects in `system_rules.py`
8. **Graceful degradation**: Semantic search falls back to token overlap. Learning scorer falls back to main LLM. MemoryAgent failures are caught and logged.

## Data Contracts

All types in `core/types.py`:

- `MemoryEntry`: content, entry_id (SHA1), learning_score, similarity_score, tags, source_turn
- `ContextMessage`: role, content, is_pinned, relevance_score, tool_call_id, tool_calls
- `LearningFeedback`: score (0-1), rationale, affected_content
- `MemoryOpResult`: op, success, trigger, detail, entries_affected
- `Skill`: skill_id, trigger_keywords, hint_message, priority

Every memory operation returns `MemoryOpResult` — preserve this contract.

## Testing

All tests are offline. No LLM calls, no network. Mock `LLMClient` for orchestrator tests.

```bash
# Core suite
python -m unittest tests.test_agemem -v

# Critical regression
python -m unittest tests.test_agemem.TestOrchestrator.test_T20_double_overflow_guard -v

# All tests
pytest tests/
```

**Critical tests**: T20 (double-boundary overflow), T19 (LTM promotion), T13-T15 (system rule firing).

**24 test files** covering: core memory ops, API endpoints, tenant isolation, user isolation, semantic search, context retrieval, query expansion, introspection, skills, tool execution, text cleaning, JSON parsing, response handling.

## Karpathy Guidelines

### 1. Think Before Coding

Don't assume. Surface assumptions. Ask when uncertain.

Before modifying memory code:
- **Which tier?** STM is ephemeral, LTM is persistent and affects all future sessions.
- **Which layer?** System Rules (deterministic), Memory Agent (LLM), or Learning Scorer (self-assessment)? Keep the separation clean.
- **Check thresholds**: All magic numbers live in `AgememConfig`. Don't hardcode.
- **Test offline**: `python -m unittest tests.test_agemem -v` — no LLM calls required.

When modifying retrieval logic:
- Semantic path (sqlite-vec) and overlap fallback must stay behaviorally aligned.
- `similarity_score` range affects STM pinning decisions (`STM_MEMORY_PIN_THRESHOLD`).

### 2. Simplicity First

Minimum code that solves the problem. Nothing speculative.

- **No speculative abstractions**: `OrchestratorFactory` exists because there are three real entry points. Don't add layers for single-use code.
- **Match existing style**: Plain dataclasses, not Pydantic. Follow this.
- **One place for thresholds**: Typing `0.75` as a literal means it belongs in `AgememConfig`.
- **Inference-only**: No training hooks, no reward shaping. Don't add them.

Red flags:
- Config flag for something that never changes at runtime
- Interface for a single implementation
- Handling "what if" scenarios that don't exist in the architecture
- 200 lines when 50 would do

### 3. Surgical Changes

Touch only what you must. Clean up only your own mess.

- Every memory op returns `MemoryOpResult` — preserve this contract.
- Don't refactor adjacent operations "while you're there."
- `force_fit` is critical infrastructure — changes need T20 validation.

File conventions:
- `core/types.py`: Add dataclass fields at the end to avoid breaking serialized data.
- `core/config.py`: Include docstrings explaining the threshold's behavioral effect.
- `memory/ltm_store.py`: Semantic changes must include the fallback path.
- `triggers/system_rules.py`: Pure functions only. No LLM calls, no side effects.
- `tenants/tenant_registry.py`: Directories starting with `_` are skipped.

When your change orphans code:
- Remove imports/variables/functions YOUR change made unused.
- Don't remove pre-existing dead code unless asked.

### 4. Goal-Driven Execution

Define success criteria. Loop until verified.

| Change Type | Verification |
|-------------|-------------|
| New threshold | Unit test with boundary values |
| LTM retrieval | T04 (ranking) + T12 (injection) pass |
| STM overflow | T20 (double-boundary) passes |
| Semantic search | Test with both enabled and disabled paths |
| Config change | `AgememConfig` round-trip serialization |
| Tenant isolation | `test_tenant_isolation.py` passes |

State the plan before implementing:
```
1. [Add threshold to AgememConfig] -> verify: config round-trips
2. [Implement in ltm_store.py] -> verify: T04, T12 pass
3. [Add boundary test] -> verify: new test passes, suite green
```

For bug fixes:
1. Write a test that reproduces the bug.
2. Make the test pass.
3. Ensure existing tests still pass.

## Common Patterns

**Adding a threshold:**
1. Add field to `AgememConfig` with default and docstring.
2. Reference via `self._config.NEW_THRESHOLD`.
3. Add test verifying boundary behavior.

**Modifying retrieval scoring:**
1. Update formula in `ltm_store.py`.
2. Keep semantic and overlap paths aligned.
3. T04 verifies ranking correctness.

**Adding a memory operation:**
1. Add op to `MemoryOp` enum in `core/types.py`.
2. Implement in the right store (STM or LTM).
3. Return `MemoryOpResult` with trigger kind.
4. Wire through `MemoryTriggerEngine` if rules/agent trigger it.

**Adding a new tenant:**
1. Create `tenants/{tenant_id}/` directory.
2. Add `tenant.yaml` with `name` and `system_prompt_path`.
3. Add `system-prompt.md` with the tenant's agent role prompt.
4. Optionally set per-tenant tool overrides in `tenant.yaml`.

## Commands

```bash
# Interactive REPL
uv run main.py                    # or: agemem

# API server
./start_server.sh                 # or: agemem-api

# Telegram bot
agemem-tgbot                      # polling-based, reads .env for BOT_TOKEN

# Run tests (no LLM required)
python -m unittest tests.test_agemem -v

# Full test suite
pytest tests/ -v

# Install dependencies
uv pip install -e ".[ingest]"

# With semantic search (default: enabled)
ENABLE_SEMANTIC_SEARCH=true uv run main.py

# Specific regression
python -m unittest tests.test_agemem.TestOrchestrator.test_T20_double_overflow_guard -v
```

## Reference

Yu, Y., Yao, L., Xie, Y., Tan, Q., Feng, J., Li, Y., & Wu, L. (2026). *Agentic Memory: Learning Unified Long-Term and Short-Term Memory Management for Large Language Model Agents*. arXiv:2601.01885.
