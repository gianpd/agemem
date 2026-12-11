# AgeMem — Agentic Memory Management

**Inference-only, privacy-first memory management for LLM agents.**

AgeMem provides unified long-term (LTM) and short-term (STM) memory via a three-layer hybrid control architecture: deterministic system rules, an LLM-driven memory agent, and self-assessed learning feedback.

> **Core thesis**: 500 perfectly curated memories on a 9B model outperform 10,000 uncurated RAG chunks on a 70B model.

Four entry points: interactive REPL, FastAPI server, Telegram bot, and MCP server. All backed by the same `Orchestrator`.

## Quick Start

```bash
# Install
git clone <repo-url> && cd agemem
uv pip install -e ".[ingest]"

# Start chatting (local llama.cpp on port 8080 by default)
uv run main.py

# Or use OpenRouter
BASE_URL=https://openrouter.ai/api/v1 \
BASE_MODEL=anthropic/claude-sonnet-4 \
API_KEY=sk-or-... \
uv run main.py
```

### Entry Points

| Command | What It Does |
|---------|--------------|
| `agemem` / `uv run main.py` | Interactive REPL with `/help`, `/tools`, `/memory`, `/stats` |
| `agemem-api` / `./start_server.sh` | FastAPI REST API on port 8010 |
| `agemem-tgbot` | Telegram bot (polling-based, reads `BOT_TOKEN` from `.env`) |
| `agemem-mcp` | MCP server over stdio (`python -m mcp_server`) |

## Architecture

```
User Input
    |
    v
Orchestrator.chat()
    |
    ├── STM.force_fit()                    pre-turn overflow guard
    ├── LTM.search(query)                  semantic or overlap retrieval
    ├── SkillManager.detect_skills()       keyword-based skill injection
    |
    ├── Tool Loop:
    │     ├── LLM call (OpenAI-compatible)
    │     ├── ToolExecutor.execute()        tools across 4 categories
    │     ├── ToolResult → STM
    │     └── LoopGuard dedup check
    |
    ├── STM.force_fit()                    post-turn overflow guard
    |
    └── Background:
          ├── LearningScorer.collect()      0-1 self-assessment
          └── MemoryTriggerEngine.process_turn()
                ├── SystemRules.evaluate()   deterministic R1-R5
                └── MemoryAgent.review()     LLM-driven decisions
```

### Three-Layer Control

| Layer | How It Works | Cost |
|-------|-------------|------|
| **System Rules** | Deterministic threshold checks (utilisation ≥ 75% → SUMMARY) | Zero LLM cost |
| **Memory Agent** | Dedicated LLM sub-agent for qualitative decisions | Lightweight model |
| **Learning Scorer** | Agent self-rates 0-1 how much it "learned" each turn | Lightweight model |

## Features

- **Double-boundary overflow guard** — Context is checked at turn start and end
- **Semantic LTM retrieval** — sqlite-vec vector search with overlap fallback
- **Context-aware retrieval** — Weighted multi-turn embedding for better recall
- **LTM introspection** — 5-tier self-management toolkit (drift, confidence, validation, compression, persistence)
- **Multi-tenant isolation** — Per-tenant system prompts, tool configs, and memory stores
- **17 tools** across 4 categories: External, Corpus, Introspection, Browser
- **MCP server** — expose memory, corpus and chat to any MCP client over stdio or Streamable HTTP
- **Skill detection** — Keyword-triggered domain hints from a YAML prompt registry
- **Graceful degradation** — Semantic search → overlap fallback, learning scorer → main LLM fallback

## Tools

| Category | Tools |
|----------|-------|
| **EXTERNAL** | `fetch_url`, `write_file`, `read_file`, `list_files` · MCP: `mcp__uwot__search_web`, `mcp__uwot__scrape_url` |
| **CORPUS** | `list_documents`, `search_metadata`, `grep_corpus`, `read_document`, `read_lines` |
| **INTROSPECTION** | `assess_conversation_drift`, `self_assess_confidence`, `validate_ltm_relevance`, `force_memory_persistence`, `validate_memory_commit` |
| **BROWSER** | `browser_navigate`, `browser_screenshot` |
| **EMAIL** | `read_inbox`, `send_email`, `reply_to_email` |

## MCP

AgeMem is both an MCP client (remote tools from `mcp_servers/catalog.yaml`)
and an MCP server:

```bash
# stdio: launch from Claude Desktop, Cursor or any MCP client
.venv/bin/python -m mcp_server --user alice

# HTTP: enable mcp.server in config.yaml, then POST /mcp
# (bearer token from AGEMEM_MCP_TOKEN)
```

| Tool | Purpose |
|------|---------|
| `search_memory` | Ranked LTM retrieval |
| `memory_stats` | STM/LTM footprint |
| `list_documents` / `search_corpus` / `read_document` | Corpus access |
| `chat` | Talk to the agent (the only write path) |

See [`docs/mcp_server.md`](docs/mcp_server.md) for configuration, security and
extension recipes (custom `ToolProvider`s, ports and transports).

## Configuration

Priority: YAML values > environment variables > `AgememConfig` defaults.

### Essential Environment Variables

```bash
BASE_URL=http://localhost:8080        # LLM API base URL
BASE_MODEL=qwen3.5-9b                 # Model name
BASE_MAX_TOKENS=12324                 # Max tokens per request
BASE_TEMPERATURE=0.1                  # Sampling temperature
API_KEY=                              # For non-local endpoints
```

### Key Thresholds

| Parameter | Default | Effect |
|-----------|---------|--------|
| `STM_TOKEN_LIMIT` | 9000 | Hard context ceiling |
| `STM_WARNING_THRESHOLD` | 0.75 | SUMMARY fires above this |
| `STM_CRITICAL_THRESHOLD` | 0.90 | FILTER + hard-drop above this |
| `LTM_PROMOTE_THRESHOLD` | 0.65 | Learning score triggers LTM promotion |
| `TRIGGER_EVERY_N_TURNS` | 5 | MemoryAgent review cadence |
| `LEARNING_SCORE_THRESHOLD_IMMEDIATE` | 0.8 | Skip cadence, promote immediately |

See `core/config.py` → `AgememConfig` for the full list with docstrings.

### Configuration Files

| File | Purpose |
|------|---------|
| `config.yaml` | API server, LLM endpoints, tool flags, tenant settings, MCP |
| `mcp_servers/catalog.yaml` | Remote MCP tool servers offered to the agent (operator-reviewed) |
| `.env` | API keys, model overrides (gitignored) |
| `tenants/*/tenant.yaml` | Per-tenant system prompt and tool overrides |

## Multi-Tenant System

```
tenants/
  _example/              # Skipped (underscore prefix)
    tenant.yaml
    system-prompt.md
  mvp-workflow/
    tenant.yaml
    system-prompt.md

agent_memory/tenants/{tenant_id}/{org_id}/   # Isolated LTM + STM
corpus/tenants/{tenant_id}/{org_id}/          # Isolated documents
```

- **Tenant** = agent role (shared system prompt, configurable tools)
- **Org** = customer isolation (private LTM, private corpus, private STM)
- Headers: `X-Agemem-Tenant-ID` (required), `X-Agemem-Org-ID` (optional)

## Document Ingestion

```bash
# Install with ingestion support
uv pip install -e ".[ingest]"

# Ingest a PDF (docling + GLiNER NER)
uv run ingest/ingest.py report.pdf

# Domain-specific label sets
uv run ingest/ingest.py paper.pdf research --labels research
uv run ingest/ingest.py contract.pdf legal --labels legal
uv run ingest/ingest.py gara.pdf bando --labels edilizia
```

Built-in label sets: `edilizia` (Italian construction/tenders), `research` (scientific papers), `legal` (contracts).

## Testing

All tests are offline — no LLM calls, no network.

```bash
# Core suite
python -m unittest tests.test_agemem -v

# MCP server + client (offline)
pytest tests/test_mcp_server.py tests/test_mcp_client.py -q

# Full suite (~38 test files)
pytest tests/ -v

# Specific regression
python -m unittest tests.test_agemem.TestOrchestrator.test_T20_double_overflow_guard -v
```

## REPL Commands

| Command | Effect |
|---------|--------|
| `/clear` | Reset STM (LTM retained) |
| `/memory` | Show LTM snapshot |
| `/stats` | Show STM statistics |
| `/forget` | Wipe LTM (with confirmation) |
| `/help` | Show help |

## Project Structure

```
agemem/
├── agents/          # Orchestrator, ToolExecutor, MemoryAgent, LearningScorer, LLMClient
├── api/             # FastAPI REST API with tenant isolation
├── core/            # Config (AgememConfig), Types, Factory, Tracing, LLM factory
├── memory/          # LTM store, STM context, Vector index, Retrieval, Introspection
├── triggers/        # System rules (R1-R5), Memory trigger engine
├── tools/           # External, Corpus, Email, Browser, Query expansion, MCP client
├── mcp_server/      # AgeMem as an MCP server (protocol, tools, transports)
├── skills/          # Keyword-triggered skill detection
├── prompts/         # YAML frontmatter prompt registry
├── tenants/         # Multi-tenant registry and configs
├── tgbot/           # Telegram bot interface
├── ingest/          # PDF ingestion (docling + GLiNER)
├── corpus/          # Tenant-isolated document storage
├── tests/           # ~38 offline test files
├── docs/            # RFCs, specs, proposals, guides
└── evaluation/      # Evaluation frameworks (HotpotQA, etc.)
```

## Reference

Yu, Y., Yao, L., Xie, Y., Tan, Q., Feng, J., Li, Y., & Wu, L. (2026). *Agentic Memory: Learning Unified Long-Term and Short-Term Memory Management for Large Language Model Agents*. arXiv:2601.01885.

## License

See [LICENSE](LICENSE).
