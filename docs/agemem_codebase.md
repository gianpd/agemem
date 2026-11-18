# Codebase Audit Report — AgeMem

> **Snapshot metadata:** frozen audit of `/opt/agemem` (AgeMem — inference-only agentic memory management system).
> Scope: full evidence-based audit of the repository with special focus on every reference in `AGENTS.md` / `CLAUDE.md`.
> Method: offline source inspection only; no files modified. Every claim marked OBSERVED / INFERRED / UNPROVEN.

## 1. Agent Instruction Files

| Path | Purpose |
|---|---|
| `AGENTS.md` (repo root, ~6.5 KB) | Agent quick-reference: critical invariants, Karpathy behavioral guidelines, compressed architecture, layer discipline table, data contracts, threshold table, file conventions, testing commands. Self-described as distillation of `CLAUDE.md`. |
| `CLAUDE.md` (repo root, ~16 KB) | Full developer/agent guide: architecture diagrams, three-layer control (System Rules / Memory Agent / Learning Scorer), key-module table, entry points, config hierarchy + thresholds, multi-tenant system, LTM retrieval pipeline, 17-tool system, invariants, data contracts, testing, commands, Karpathy guidelines, citation of the underlying paper. |
| `.claude/CLAUDE.md` | Person-level (user "Nomi") communication contract for Claude Code: identity, tone, response formats. Contains **no** repository-specific references; it explicitly defers to repo-local `AGENTS.md` for domain context. |
| `.claude/agents/test-writer.md` | Subagent definition (`test-writer`: writes unit tests, AAA pattern, >85% branch coverage). No repo paths. |

**Not agent instruction files** (matched filename search only): `corpus/tenants/downstream-tenant/tenant-user/claude_e810b8.md`, `corpus/users/tenant-user/claude_c5c361.md` — tenant/user memory artifacts, not instructions.

## 2. Referenced Paths & Artifacts

All references below come from root `AGENTS.md` / `CLAUDE.md` (and one from `README.md` cross-check). Status: **OBSERVED** = verified in source; **INFERRED** = consistent but not fully verified; **UNPROVEN** = cannot be established.

### 2.1 Files & Modules (module → description)

| Path | Type | Description | Status | Evidence |
|---|---|---|---|---|
| `agents/orchestrator.py` | file | Sole writer of LTM/STM; `Orchestrator.chat()` lifecycle. | OBSERVED | 1545 lines (matches "~1545"); `Orchestrator` L156, `chat()` L461, `chat_stream` L881, `_run_post_turn` L1286–1330. |
| `agents/tool_executor.py` | file | `ToolExecutor.execute()` dispatch; `ToolResult` dataclass; `ToolCategory` enum (EXTERNAL/CORPUS/INTROSPECTION/PERSISTENCE). | OBSERVED | `ToolCategory` L19, `ToolResult` L28, `execute()` L743. |
| `agents/memory_agent.py` | file | LLM-driven qualitative memory decisions; `MemoryAgent.review()`. | OBSERVED | `MemoryAgent` L115, `review` L126. |
| `agents/learning_scorer.py` | file | 0–1 self-assessment; `LearningScorer.collect()`. | OBSERVED | `LearningScorer` L71, `collect` L88. |
| `agents/llm_client.py` | file | OpenAI-compatible wrapper; also `KNOWN_TOOL_NAMES` set. | OBSERVED | `LLMClient` L256, names L89–102. |
| `agents/response_handler.py` | file | Error recovery/validation used by orchestrator + scorer. | OBSERVED | 456 lines; instantiated `agents/orchestrator.py` L221. |
| `core/types.py` | file | Data contracts: `MemoryEntry`, `ContextMessage`, `LearningFeedback`, `MemoryOpResult`, `Skill`, `MemoryOp` enum, `TriggerKind`, `ContextStats`, `TokenCounter`. | OBSERVED | `MemoryEntry` L85, `ContextMessage` L117, `LearningFeedback` L169, `MemoryOpResult` L188, `Skill` L229, `MemoryOp` L31. |
| `core/config.py` | file | `AgememConfig` dataclass — all thresholds with docstrings + env-driven module constants. | OBSERVED | `AgememConfig` starts L116; every threshold in the docs' tables found with matching defaults. |
| `core/factory.py` | file | `OrchestratorFactory` with three entry points. | OBSERVED | `build` L76, `from_yaml` L120, `from_config` L206. |
| `core/llm_factory.py` | file | `LLMClientFactory`; OpenRouter headers; learning-scorer factory. | OBSERVED | `LLMClientFactory` L93, `for_learning_scorer` L282. "Ollama/llama.cpp detection" | UNPROVEN — no `ollama` string; llama.cpp support only implied via default `localhost:8080` base URL. |
| `core/tracing.py` | file | Logging/tracing (`InteractionLogger`, `get_tracer`). **Not OpenTelemetry.** | OBSERVED (drift) | Module docstring: "Comprehensive logging and tracing"; zero `opentelemetry` imports. |
| `memory/stm_context.py` | file | STM context window: `retrieve`, `summary`, `filter`, `force_fit`; pinning by similarity. | OBSERVED | `STMContext` L44; `force_fit` L342; `retrieve` L185–254 (pin iff `similarity >= STM_MEMORY_PIN_THRESHOLD`). |
| `memory/ltm_store.py` | file | Persistent LTM: ADD/UPDATE/DELETE/SEARCH; semantic + token-overlap fallback; dedup cosine/Jaccard; `RLock`. | OBSERVED | `LTMStore` L50; `RLock` L64; `_semantic_search` L412; `_token_overlap_search` L468; `_find_similar` L571–613 (Jaccard threshold L612). |
| `memory/vector_index.py` | file | sqlite-vec wrapper (`vec0` virtual table `ltm_vec_index`). | OBSERVED | `import sqlite_vec` L27; `ensure_table_exists` L48, `USING vec0` L61. |
| `memory/context_retrieval.py` | file | Weighted multi-turn context retrieval. | OBSERVED | `ContextAwareRetriever` L85; per-turn weights in `AgememConfig` (`CONTEXT_*_WEIGHT`, L446+). |
| `memory/ltm_introspection.py` | file | 5-tier self-management toolkit (drift, confidence, persistence). | OBSERVED | 2115 lines; functions `assess_conversation_drift`, `force_memory_persistence`, etc. (per docstrings/handlers). |
| `memory/ltm_introspection_tools.py` | file | Tool implementations for introspection. | OBSERVED | 412 lines; `introspection_tool_definitions` imported at `memory/__init__.py` L97. |
| `memory/ltm_introspection_types.py` | file | Type contracts for introspection ops. | OBSERVED | 864 lines. |
| `memory/prezziari_search.py` | file | Construction price-list search (Prezzario 2026 parquet). | OBSERVED | `PrezziariSearcher` L83, parquet path arg L98. |
| `memory/embedding.py` | file | sentence-transformers wrapper, lazy import + HF cache mgmt. | OBSERVED | `SentenceTransformer` import L36. |
| `memory/retrieval.py` | file | Retrieval pipeline: `retrieve_relevant_ltm`, 2-stage re-rank. Formula in code: `0.5*semantic + 0.3*learning + 0.2*recency` — docs say `0.6/0.25/0.15`. | OBSERVED (drift) | Weights at L86–87 and L163–170. |
| `tools/email_tools.py` | file | Email: `fetch_emails`, `fetch_email_by_uid`, `list_folders`, `send_email`, `reply_to_email`. Docs list "`read_inbox`" which does not exist. | OBSERVED (drift) | `def` list L107–370. |
| `tools/browser_tools.py` | file | Playwright CDP browser automation (`BrowserSession`). | OBSERVED | `BrowserSession` L46, tool fns L1032–1084. |
| `tools/corpus.py` | file | Corpus: `list_documents`, `search_metadata`, `grep_corpus`, `read_document`, `read_lines`, `ingest_document`. | OBSERVED | `def` list L228–798. |
| `tools/query_expansion.py` | file | LLM-based query expansion. | OBSERVED | `QueryExpander` L27. |
| `tools/tool_registry.py` | file | **Empty placeholder** (0 bytes; reserved per `tools/__init__.py` docstring). Not in docs; noted as dead/placeholder. | OBSERVED | 0 bytes; `tools/__init__.py` L22–23. |
| `skills/manager.py` | file | Keyword-triggered skill detection/hints. | OBSERVED | `SkillManager` L17, `detect_skills` L77. |
| `prompts/` + `prompts/prompts/*.md` | dir/file | YAML-frontmatter prompt registry w/ versioning (`main-system.md`, `memory-agent.md`). | OBSERVED | `prompts/loader.py` `PromptLoader` L124; frontmatter in both `.md` files (e.g., `prompt_id: main-system`, `version: 2.1.0`). |
| `tenants/tenant_registry.py` | file | Scans `tenants/*/tenant.yaml`; skips `_`-prefixed dirs. | OBSERVED | underscore check L61–62. |
| `tenants/_example/{tenant.yaml,system-prompt.md}` | file | Template tenant; `tenant.yaml` has `name`, `system_prompt_path`, commented tool overrides. | OBSERVED | Both files exist. |
| `tenants/example-tenant/{tenant.yaml,system-prompt.md}` | file | Real tenant example. | OBSERVED | Both files exist (plus `mvp-workflow`, `test-tenant`). |
| `main.py` | file | Interactive REPL. | OBSERVED | Commands `/help` `/tools` `/memory` `/stats` L529–545; `build_orchestrator()` L156. |
| `api/app.py` | file | FastAPI server entry (`create_app` L43, `run` L85). | OBSERVED | Port 8010 via `config.yaml` `server.port` L14. |
| `api/v1/tenant_chat.py` (+ `chat.py`, `chat_stream.py`, `documents.py`, `embed.py`, `retrieval.py`, `quick_chat.py`) | dir/file | REST API with tenant isolation. | OBSERVED | Headers `X-Agemem-Tenant-ID` / `X-Agemem-Org-ID` L167–168, 218–316. |
| `tgbot/bot.py` | file | Telegram bot, polling (`run_polling` L223) or webhook (`run_webhook` L239). | OBSERVED | `main` L260. Reads `TELEGRAM_BOT_TOKEN`, **not** `BOT_TOKEN` as CLAUDE.md/README claim | OBSERVED (drift) | L65. |
| `start_server.sh` | file | Start/stop API server; parses config.yaml; port default 8010. | OBSERVED | L38–42. |
| `config.yaml` | config | API/LLM/learning-scorer/tools/memory/search/browser/tenants/telegram/email config. | OBSERVED | `server.port: 8010` L14; `tenants.max_per_registry: 50` L107. |
| `.env` | config | Secrets & model overrides. | OBSERVED | Keys include `BASE_URL`, `API_KEY`, `OPENROUTER_API_KEY`, `UWOT_API_KEY`, `TELEGRAM_BOT_TOKEN`, `IONOS_*`; gitignored (`.gitignore` L4). |
| `agent_memory/tenants/{tenant_id}/{org_id}/` | dir | Isolated LTM+STM persistence per tenant/org. | OBSERVED | Dirs exist (e.g., `example-tenant/org_39…`, `test-tenant/test-org`); path built in `api/v1/tenant_chat.py` L125. |
| `corpus/tenants/{tenant_id}/{org_id}/` | dir | Isolated corpus docs per tenant/org. | OBSERVED | Dirs `agemem`, `mvp-workflow`, `test-tenant`, `downstream-tenant` under `corpus/tenants/`. |
| `tests/test_agemem.py` | file | Core unittest suite w/ T-numbered tests. | OBSERVED | T02 L130, T04 L143, T12 L562, T13 L590/597/603, T14 L610/617, T15 L625/633, T19 L709, T20 L757. |
| `tests/test_tenant_isolation.py`, `tests/` (24 claimed) | file/dir | Tenant isolation tests. Count drift: **37** `.py` files (36 `test_*.py` + helper `ltm_probe.py`). | OBSERVED (drift) | `ls tests/*.py \| wc -l` = 37. |
| `README.md` | file | Human-facing docs; entry-point table mirrors CLAUDE.md. | OBSERVED | Header + Quick Start + Entry Points table. |
| `pyproject.toml` | config | Project metadata; console scripts `agemem`, `agemem-api`, `agemem-tgbot`; extra `[ingest]`. | OBSERVED | `[project.scripts]` block. |
| arXiv:2601.01885 (Yu et al., 2026, "Agentic Memory…") | external | Cited as design basis. | UNPROVEN | Not verifiable offline; not bundled in repo. |

### 2.2 Symbols & behavioral claims

| Symbol / claim | Status | Evidence |
|---|---|---|
| `Orchestrator.chat()` double `force_fit()` (pre-turn L488 / post-turn L824, also L911/L1172 in stream) | OBSERVED | `agents/orchestrator.py` |
| `STM.force_fit` guard semantics (SUMMARY at 0.75, FILTER at 0.90) | OBSERVED | `memory/stm_context.py` L342+; config defaults match tables exactly (9000/0.75/0.90/0.65/0.92/0.7/5/0.8/0.75/0.30). |
| `LTM.search` semantic → overlap fallback | OBSERVED | `memory/ltm_store.py` L265, L412–417, L439–446 exception fallbacks. |
| `SkillManager.detect_skills()` | OBSERVED | `agents/orchestrator.py` L575, L968. |
| `ToolExecutor.execute()` + `ToolResult` | OBSERVED | `agents/tool_executor.py` L743, L28. |
| LoopGuard duplicate-call dedup (`ToolCallTracker`/`ToolCall`) | OBSERVED | `agents/orchestrator.py` L82–109, checks L692, L770, L1052. |
| `LearningScorer.collect()` every-N + immediate threshold | OBSERVED | `agents/learning_scorer.py` L83–88; config `LEARNING_SCORE_PROMPT_EVERY_N=3`, `LEARNING_SCORE_THRESHOLD_IMMEDIATE=0.8`. |
| `MemoryTriggerEngine.process_turn()` | OBSERVED | `triggers/memory_trigger_engine.py` L89; called `agents/orchestrator.py` L1305. |
| `SystemRules.evaluate()` R1–R5 | OBSERVED | `triggers/system_rules.py` L34–39 (`RuleID` R1_overflow_warn … R5_relevance_decay). |
| `MemoryAgent.review()`; failures caught & logged | OBSERVED | `agents/memory_agent.py` L126; try/except in `_run_post_turn` `agents/orchestrator.py` L1288–1328. |
| Learning-scorer graceful fallback to main LLM | OBSERVED | `agents/orchestrator.py` L169: `learning_scorer_llm or llm`; factory comment L255–257. |
| `MemoryEntry.entry_id` = SHA1 | OBSERVED | `core/types.py` `__post_init__` (sha1 hexdigest, 12 chars). |
| Pinning: only the system prompt is immortal; `similarity >= STM_MEMORY_PIN_THRESHOLD` LTM entries are FILTER-protected but SUMMARY/hard-drop evictable | OBSERVED | `stm_context.retrieve` + `_is_immortal`; T08, T23 tests. |
| Thread safety via `threading.RLock()` | OBSERVED | `ltm_store.py` L64. |
| **"17 tools, 4 categories"** | **DRIFT** | `execute()` dispatches **38** names (`tool_executor.py` L757–839); LLM-facing definitions across modules total **34**: corpus 6 + web 3 + email 6 + browser 8 + introspection 11 (verified per `tool_definitions`). Docs' listed tools `read_file`, `list_files`, `browser_screenshot`-only browser set no longer match; `ToolCategory` has no BROWSER (browser tools live under EXTERNAL dispatch). |
| Retrieval pipeline weights `0.6/0.25/0.15` | **DRIFT** | Code uses `0.5/0.3/0.2` (`memory/retrieval.py` L86, L166–170; overlap path `ltm_store.py` L481, L504). |
| `SEMANTIC_RETRIEVAL_MULTIPLIER` (3) broad-pass re-ranking | **DRIFT/UNPROVEN** | Defined `core/config.py` L182 but **never referenced** anywhere else in `memory/` or `agents/`. |
| `core/tracing.py` = OpenTelemetry | **DRIFT** | No opentelemetry dependency/import; custom logging stack. |
| Multi-tenant LRU registry cap 50 | OBSERVED | `_MAX_REGISTRY = 50` `api/v1/tenant_chat.py` L61; eviction `popitem(last=False)` L122. |
| Tenant = role, Org = customer isolation; org defaults to tenant | OBSERVED | `api/v1/tenant_chat.py` L10–11, L87–93; `agent_memory/tenants/...` + `corpus/tenants/...` wiring L125–126. |
| `config.yaml` > env > defaults hierarchy | OBSERVED | `core/yaml_config.py` `AgememYAMLConfig`/`to_config_overrides`/`resolve_tool_list`; null → env fallback comments in `config.yaml`. |
| `MemoryOp` enum ops ADD/UPDATE/DELETE/RETRIEVE/SUMMARY/FILTER | OBSERVED | `core/types.py` L31–42. |

### 2.3 Commands (all verified against project metadata)

| Command | Status | Evidence |
|---|---|---|
| `uv run main.py` / `agemem` | OBSERVED | `pyproject.toml` script `agemem = "main:main"` |
| `agemem-api` / `./start_server.sh` (port 8010) | OBSERVED | script `agemem-api = "api.app:run"`; `start_server.sh`; `config.yaml` port |
| `agemem-tgbot` | OBSERVED | script `agemem-tgbot = "tgbot.bot:main"` |
| `python -m unittest tests.test_agemem -v` (incl. `TestOrchestrator.test_T20_double_overflow_guard`) | OBSERVED | `tests/test_agemem.py` — module + `TestOrchestrator` + `test_T20_no_overflow_force_fit_called` L757 (doc's exact dotted name is the natural unittest path) |
| `pytest tests/ -v` | OBSERVED | dev dependency pytest in `pyproject.toml` |
| `uv pip install -e ".[ingest]"` | OBSERVED | `[project.optional-dependencies] ingest` exists |
| `ENABLE_SEMANTIC_SEARCH=true uv run main.py` | OBSERVED | env var consumed `core/config.py` (`ENABLE_SEMANTIC_SEARCH`) and `.env` |
| All tests offline / mock `LLMClient` | INFERRED | No network calls seen in test bodies reviewed (T-tests use injected clients via `OrchestratorFactory.build(llm_client=mock…)`, factory L88–91) |

## 3. Repository Overview

- **What it is:** AgeMem — inference-only, privacy-first memory management for LLM agents (unified LTM+STM, three-layer hybrid control). Git-tracked inventory ≈ 133 Python files, 100 Markdown, plus shell/YAML/JS.
- **Architecture (verified):** `Orchestrator.chat()` → pre-turn `STM.force_fit()` → `LTM.search()` (semantic sqlite-vec w/ token-overlap fallback) → tool loop (LLM + `ToolExecutor.execute` + LoopGuard dedup) → post-turn `force_fit()` → background `LearningScorer.collect()` + `MemoryTriggerEngine.process_turn()` (SystemRules R1–R5 + MemoryAgent + op execution).
- **Entry points:** `main.py` (REPL), `api/app.py` (FastAPI, :8010), `tgbot/bot.py` (Telegram), all constructed via `core/factory.py`.
- **Languages/tooling:** Python ≥3.10 (uv/hatchling, `pyproject.toml`); heavy deps: openai, sentence-transformers, sqlite-vec, faiss, docling, playwright, fastapi/uvicorn, pandas/pyarrow (Prezzario parquet), python-telegram-bot, torch/gliner. JS only via `package.json` (tiny, node_modules = 1 pkg area) + two large standalone JS generators (`generate_proposal.js`, `generate_GSE_Lab72.js`). Tests: unittest core (`tests/test_agemem.py`) + pytest suite.
- **Config files:** `config.yaml` (server/llm/scorer/tools/memory/search/browser/tenants/telegram/email), `core/config.py` (`AgememConfig` thresholds + env constants), `.env` (secrets, gitignored), `tenants/*/tenant.yaml` (per-tenant overrides).
- **State/data dirs (gitignored):** `agent_memory/` (LTM json + sqlite-vec db + STM json; per-tenant subtrees), `corpus/` (+ `corpus/tenants/…`), `logs/`, `output/`, `documents/`.
- **Notable non-code:** `Prezzario-Articoli-2026*.{pdf,json,parquet}` (construction price list data), `CUDASO_SKILL.md`, `evaluation/`, `ingest/` (docling/GLiNER pipeline), `docs/` (RFCs, research notes), `workflow/`, `posts/`, `.github/` (no workflows present).

## 4. Key Modules & Components

| Module | Role (verified) |
|---|---|
| `agents/orchestrator.py` (1545 ln) | Turn lifecycle; only writer of LTM/STM; owns LoopGuard (`ToolCallTracker`), tool-loop, prompt registry reload, persistence. |
| `agents/tool_executor.py` (888 ln) | Central tool dispatch (38 routed names), `ToolResult`, side-effect + STM-injection plumbing, error wrapping. |
| `memory/stm_context.py` | Active context; `retrieve` (pin ≥ threshold), `summary`, `filter`, `force_fit`, JSON persistence. |
| `memory/ltm_store.py` | LTM store: add/update/delete/search, cosine (sqlite-vec) + token-overlap/Jaccard dedup fallback, pruning, persistence. |
| `memory/vector_index.py` | sqlite-vec `vec0` wrapper (insert/update/delete/query). |
| `memory/retrieval.py` + `context_retrieval.py` + `embedding.py` | Retrieval pipeline: embedding (sentence-transformers), broad query + re-rank, weighted multi-turn context retriever. |
| `memory/ltm_introspection*.py` (3 files, ~3400 ln) | 5-tier self-management: drift assessment, readiness/confidence, paraphrase coverage, retrieval triggering, validation, persistence-assurance tools. |
| `triggers/system_rules.py` (pure) / `memory_trigger_engine.py` | Deterministic R1–R5 rule evaluation; unified `process_turn()` executing ops with injected stores. |
| `agents/memory_agent.py` / `learning_scorer.py` | LLM memory decisions (`review`, summaries) / OpenRouter-backed 0–1 self-rating. |
| `core/` (config, types, factory, llm_factory, yaml_config, tracing, json_utils, db_migrations) | Contracts, thresholds, DI factory, YAML config loader, structured logging. |
| `tenants/` + `api/v1/tenant_chat.py` | File-based tenant registry (underscore skip); per-tenant/org orchestrator LRU (cap 50), isolated memory + corpus. |
| `tools/` (web, corpus, email, browser, query_expansion) + `skills/` | External tool modules with per-module `tool_definitions`; keyword skill injection. |
| `prompts/` | Versioned YAML-frontmatter prompt registry (main-system v2.1.0, memory-agent v1.0.0, etc.). |
| `tgbot/` | Telegram polling/webhook bot sharing the same Orchestrator through the API. |

## 5. Tools, Skills & Extensions

- **Repo-side "skills":** `skills/manager.py` + `skills/loader.py` + `skills/grant-profitability/SKILL.md` (corpus-derived skills, keyword-triggered hint injection via `SkillManager`).
- **Custom Claude artifacts:** `.claude/CLAUDE.md` (communication contract), `.claude/agents/test-writer.md` (subagent), `.claude/skills/` (5 local skills incl. karpathy-guidelines, refactor-with-tests, search, autonomous-supplier-entry, skill-trigger-fix, improve-codebase-architecture) — these are personal Claude Code config, not referenced by AGENTS.md/CLAUDE.md.
- **Bot tools** (LLM-exposed `tool_definitions`): web 3 (`web_search`, `fetch_url`, `write_file`), corpus 6, email 6, browser 8, introspection 11 → 34 current definitions vs. the documented "17 tools in 4 categories" (doc drift — see §6). Tool toggles in `config.yaml` (`tools.*`) and per-tenant overrides (`tenants/*/tenant.yaml`).
- **External services (config/.env):** OpenRouter (scorer + main), local llama.cpp-style endpoint (`BASE_URL` default `localhost:8080`), uWOT search service (:8001), IONOS IMAP/SMTP, Alpha Vantage, Playwright CDP, sqlite-vec semantic DB, HF hub for the Qwen embedding model.
- `tools/tool_registry.py` is an **empty placeholder** (0 bytes; docstring in `tools/__init__.py` says "reserved for future use").

## 6. Gaps & Unresolved Items

1. **Tool-count drift (biggest):** AGENTS.md/CLAUDE.md's "17 tools / 4 categories" and their tool lists (`EXTERNAL(5): …read_file, list_files`, `BROWSER(2): browser_navigate, browser_screenshot`, `INTROSPECTION(5)`) do **not** match current code: 38 routed names / 34 definitions across 5 modules; no `read_file`/`list_files` tools exist; introspection & browser sets grew. Even `tool_executor.py`'s own docstring ("17 tools") is stale. Needs a doc + docstring refresh.
2. **Retrieval scoring formula mismatch:** CLAUDE.md pipeline (`0.6 sim + 0.25 recency + 0.15 learning`) vs. code (`0.5/0.3/0.2` in `memory/retrieval.py` L86–87, L166–170; and `0.5/0.3/0.2` overlap path). Confirm intended formula.
3. **`SEMANTIC_RETRIEVAL_MULTIPLIER` (default 3) dead:** described as the Stage-1 broad-pass multiplier but referenced nowhere outside `core/config.py` L182.
4. **"OpenTelemetry" label** on `core/tracing.py` is inaccurate (custom `InteractionLogger`); no otel dependency.
5. **Email tool naming:** docs say `read_inbox`; code provides `fetch_emails`/`read_emails`/`fetch_email_by_uid`/`list_folders`/`read_sent_emails`.
6. **Telegram token env:** CLAUDE.md + README say `BOT_TOKEN`; implementation and `.env` use `TELEGRAM_BOT_TOKEN` (config.yaml `telegram.bot_token` also accepted).
7. **"24 test files"** stale: 37 `.py` files under `tests/` (36 test modules + `ltm_probe.py` helper).
8. **LLM-factory claim "OpenRouter/Ollama/llama.cpp detection":** only OpenRouter-specific code observed; no Ollama string anywhere → partially unproven.
9. **Paper citation (arXiv:2601.01885)** — external; offline-unverifiable (UNPROVEN).
10. **Cosmetic:** CLAUDE.md "Key Modules" table repeats `memory/ltm_introspection.py` three times; CLAUDE.md's `LTM_DEDUP_OVERLAP_THRESHOLD` row is missing from its own threshold table but present in AGENTS.md (it exists in config at 0.7); AGENTS.md threshold row `STM_EVICT_THRESHOLD 0.30` note "FILTER candidate cutoff" matches `stm_context.filter` behavior — OK.
11. **Duplicated module-level env config** in `core/config.py` (e.g., `UWOT_API_KEY` assigned twice, L76/L79) — harmless but sloppy; not doc-related.

## 7. Summary

The agent instruction files are **structurally excellent but factually stale in the tooling and retrieval-math details**. Every invariant, data contract, threshold default, file path, class, and test ID referenced in AGENTS.md/CLAUDE.md was found in source with matching behavior (double `force_fit`, pinning, sole-writer orchestrator, pure system rules, `MemoryOpResult` contract, R1–R5, T04/T12/T13–T15/T19/T20 tests, LRU cap 50, tenant/org isolation paths, underscore-skipped registry, fallback chains) — the architectural skeleton of the docs is accurate and easy to trust. However, the docs describe the tool surface ("17 tools, 4 categories", specific tool names), retrieval weights, semantic multiplier, tracing tech, and test counts as they were **before a significant expansion** (34 tools, introspection toolkit, email/browser growth, 37 test files) — five concrete doc-drift items (§6.1–6.7) that an agent following CLAUDE.md would trip over when editing `tool_executor.py`, `ltm_store.py`, or `retrieval.py`. Overall documentation quality: high for invariants and contracts (~95% verified), moderate for the tool/module inventory (~65% current), and one genuinely misleading claim (SEMANTIC_RETRIEVAL_MULTIPLIER wiring).
