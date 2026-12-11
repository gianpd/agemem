# The YAML-First Configuration Pattern for LLM Agents

A reproducible, production-ready guide extracted from the AgeMem codebase.

---

## Table of Contents

1. [Why YAML-First](#1-why-yaml-first)
2. [The Three-Source Hierarchy](#2-the-three-source-hierarchy)
3. [The Pattern, Step by Step](#3-the-pattern-step-by-step)
4. [Full File List](#4-full-file-list)
5. [The `config.yaml` File](#5-the-configyaml-file)
6. [The Typed Intermediate Layer (`core/yaml_config.py`)](#6-the-typed-intermediate-layer-coreyaml_configpy)
7. [The LLM Factory (`core/llm_factory.py`)](#7-the-llm-factory-corellm_factorypy)
8. [The Runtime Config Dataclass (`core/config.py`)](#8-the-runtime-config-dataclass-coreconfigpy)
9. [The Factory That Wires It Together (`core/factory.py`)](#9-the-factory-that-wires-it-together-corefactorypy)
10. [Entry Points: API Server and REPL](#10-entry-points-api-server-and-repl)
11. [The `.env` File](#11-the-env-file)
12. [Common Operations](#12-common-operations)
13. [What Not to Do](#13-what-not-to-do)
14. [Adapting This to Your Own Codebase](#14-adapting-this-to-your-own-codebase)

---

## 1. Why YAML-First

Commit your `config.yaml` and your deployments become self-documenting and reproducible.
You never ask "what model is production using?" because the answer is in the file.

| Property | `.env`-only | `config.yaml` |
|----------|-------------|---------------|
| Commit to git | No (secrets) | Yes (structure + non-secret defaults) |
| Nested structure | No (flat keys) | Yes (hierarchical sections) |
| Type safety | No (strings only) | No (YAML scalars), but we enforce types in the parser |
| Tool configuration | Awful (`TOOLS_WEB_SEARCH=true`) | Clean (`tools: { web_search: true }`) |
| Multi-model setup | Ugly prefixes | Natural sections (`llm:`, `learning_scorer:`) |
| Onboard a new dev | Read 40 env vars | Read one file with comments |

The key insight: **YAML holds structure and non-secret defaults. `.env` holds secrets and overrides.**
This gives you the best of both worlds—git-committable structure with gitignored credentials.

---

## 2. The Three-Source Hierarchy

Every value is resolved in this order (highest wins):

```
1. YAML explicit value (if not null)
2. Environment variable (from .env or system)
3. Hardcoded default in the dataclass
```

In code terms, each field goes through a resolver:

```python
def _resolve_str(yaml_val, env_key, default):
    if yaml_val is not None:
        return yaml_val          # YAML wins
    env_val = os.getenv(env_key)
    return env_val if env_val is not None else default  # env → default
```

This means:

- Secrets (`api_key`) are `null` in YAML → resolved from `OPENROUTER_API_KEY` in `.env`.
- Model names are explicit in YAML → committed changes mean "we changed the model."
- Thresholds are explicit in YAML → committed changes mean "we tuned the system."

---

## 3. The Pattern, Step by Step

The pipeline has four stages:

```
config.yaml          (human-editable, committed)
    │
    ▼
AgememYAMLConfig     (typed dataclasses, one per section)
    │
    ▼
LLMConfig            (flat config for LLM client creation)
    │
    ▼
AgememConfig         (runtime thresholds + settings)
    │
    ▼
Orchestrator         (the running agent)
```

**Why two config dataclasses?** `AgememYAMLConfig` mirrors the YAML file structure exactly (sections: `llm`, `memory`, `tools`, etc.). `AgememConfig` is a flat bag of runtime thresholds consumed across the codebase. The factory bridges them with `to_config_overrides()`.

---

## 4. Full File List

| File | Role |
|------|------|
| `config.yaml` | Single source of truth. Committed to git. |
| `core/yaml_config.py` | Loads YAML → typed dataclasses. Resolves env fallbacks. |
| `core/llm_factory.py` | Creates `LLMClient` from `LLMConfig`. Handles local vs remote endpoints. |
| `core/config.py` | Runtime `AgememConfig` dataclass. All thresholds live here. |
| `core/factory.py` | `OrchestratorFactory` — wires everything together. Three entry points. |
| `.env` | Secrets and local overrides. Gitignored. |
| `.env.example` | Template for `.env`. Documented, committed. |

---

## 5. The `config.yaml` File

Start with a clean, commented YAML file. Every section maps to a module concern.

```yaml
# config.yaml — Single source of truth for agent configuration.
#
# Explicit values take priority over environment variables.
# Set a value to null to force environment variable resolution.
# Secrets (api_key) should ALWAYS be null here — use .env.

# ── Server ──────────────────────────────────────────────
server:
  host: "0.0.0.0"
  port: 8010
  cors_origins: ["*"]
  reload: false

# ── Main LLM ────────────────────────────────────────────
llm:
  base_url: "https://openrouter.ai/api"    # or "http://localhost:8080" for local
  model: "deepseek/deepseek-v4-flash"      # model identifier for your provider
  max_tokens: 18000
  temperature: 0.6
  api_key: null              # → API_KEY or OPENAI_API_KEY from .env
  timeout: 300.0

# ── Secondary LLM (e.g., scoring, summarization) ────────
learning_scorer:
  enabled: true
  base_url: "https://openrouter.ai/api"
  model: "minimax/minimax-m3"
  api_key: null              # → LEARNING_SCORER_API_KEY or OPENROUTER_API_KEY
  max_tokens: 1024
  temperature: 0.6

# ── Tool Flags ─────────────────────────────────────────
tools:
  web_search: true
  browser: false
  corpus: true
  introspection: true
  email: true

# ── Memory System ──────────────────────────────────────
memory:
  persist_dir: "agent_memory"
  stm_token_limit: 9000
  enable_semantic_search: true
  semantic_embedding_model: "Qwen/Qwen3-Embedding-0.6B"
  semantic_embedding_dim: 1024
  enable_query_expansion: false
  query_expansion_n_variants: 3
  learning_score_prompt_every_n: 3
  trigger_every_n_turns: 5
  ltm_dedup_threshold: 0.7
```

### Rules for the YAML file

1. **Secrets are always `null`**. `api_key`, `password`, `bot_token` — these must resolve from `.env`.
2. **Everything else has an explicit value**. This is the point of YAML-first: you can read the file and know the configuration.
3. **Add comments**. The YAML file is documentation, not just data.
4. **One section per concern**. Don't merge `llm` and `learning_scorer` into one blob. Separate sections allow separate models, endpoints, and API keys.
5. **Use null for "not configured" optional features**. A disabled feature should still have its section present with `enabled: false` — this documents what *could* be configured.

---

## 6. The Typed Intermediate Layer (`core/yaml_config.py`)

This is the heart of the pattern. It does three things:

### 6.1 Typed Dataclasses (one per YAML section)

```python
from dataclasses import dataclass, field
from typing import Optional

@dataclass
class LLMSection:
    base_url: str = "http://localhost:8080"
    model: str = "gpt-4o-mini"
    max_tokens: int = 4096
    temperature: float = 0.7
    api_key: Optional[str] = None       # null → resolved from env
    timeout: float = 300.0

@dataclass
class ToolsSection:
    web_search: bool = True
    browser: bool = False
    corpus: bool = True
    email: bool = False

@dataclass
class MemorySection:
    persist_dir: str = "agent_memory"
    stm_token_limit: int = 9000
    enable_semantic_search: bool = True
    # ... more fields

@dataclass
class AgememYAMLConfig:
    """Complete configuration loaded from YAML."""
    server: ServerConfig = field(default_factory=ServerConfig)
    llm: LLMSection = field(default_factory=LLMSection)
    learning_scorer: LearningScorerSection = field(default_factory=LearningScorerSection)
    tools: ToolsSection = field(default_factory=ToolsSection)
    memory: MemorySection = field(default_factory=MemorySection)
```

### 6.2 Resolution Helpers

Type-aware helpers that enforce the three-source hierarchy:

```python
import os

def _resolve_str(yaml_val: Optional[str], env_key: str, default: str) -> str:
    """YAML value → env var → hardcoded default."""
    if yaml_val is not None:
        return yaml_val
    env_val = os.getenv(env_key)
    return env_val if env_val is not None else default

def _resolve_optional_str(yaml_val: Optional[str], env_key: str) -> Optional[str]:
    """For secrets and optional fields. YAML wins if non-null, else env, else None."""
    if yaml_val is not None:
        return yaml_val
    return os.getenv(env_key)

def _resolve_int(yaml_val: Optional[int], env_key: str, default: int) -> int:
    if yaml_val is not None:
        return yaml_val
    env_val = os.getenv(env_key)
    return int(env_val) if env_val is not None else default

def _resolve_bool(yaml_val: Optional[bool], env_key: str, default: bool) -> bool:
    if yaml_val is not None:
        return yaml_val
    env_val = os.getenv(env_key)
    if env_val is not None:
        return env_val.lower() in ("true", "1", "yes")
    return default
```

### 6.3 Section Parsers

One parser per section. Each reads the raw YAML dict and produces a typed dataclass.

```python
def _parse_llm(raw: dict) -> LLMSection:
    s = raw.get("llm", {})
    return LLMSection(
        base_url=_resolve_str(s.get("base_url"), "BASE_URL", "http://localhost:8080"),
        model=_resolve_str(s.get("model"), "BASE_MODEL", "gpt-4o-mini"),
        max_tokens=_resolve_int(s.get("max_tokens"), "BASE_MAX_TOKENS", 4096),
        temperature=_resolve_float(s.get("temperature"), "BASE_TEMPERATURE", 0.7),
        api_key=_resolve_optional_str(s.get("api_key"), "API_KEY")
                 or os.getenv("OPENAI_API_KEY"),
        timeout=_resolve_float(s.get("timeout"), "LLM_TIMEOUT", 300.0),
    )
```

### 6.4 Public Loader

```python
import yaml

def load_config(path: Optional[Path] = None) -> AgememYAMLConfig:
    """Load and parse the YAML config file."""
    if path is None:
        path = _find_config_path()   # AGEMEM_CONFIG env → config.yaml in root

    with open(path) as f:
        raw = yaml.safe_load(f) or {}

    return AgememYAMLConfig(
        server=_parse_server(raw),
        llm=_parse_llm(raw),
        learning_scorer=_parse_learning_scorer(raw),
        tools=_parse_tools(raw),
        memory=_parse_memory(raw),
    )

def _find_config_path() -> Path:
    env_path = os.getenv("MYAPP_CONFIG")
    if env_path:
        p = Path(env_path)
        if not p.exists():
            raise FileNotFoundError(f"MYAPP_CONFIG points to non-existent file: {p}")
        return p

    default = Path(__file__).resolve().parent.parent / "config.yaml"
    if default.exists():
        return default

    raise FileNotFoundError("No config.yaml found. Create one or set MYAPP_CONFIG.")
```

### 6.5 Conversion Helpers

These bridge between the YAML config and the LLM/client factories:

```python
def to_llm_config(cfg: AgememYAMLConfig) -> LLMConfig:
    """Convert YAML section → flat LLM config."""
    return LLMConfig(
        base_url=cfg.llm.base_url,
        model=cfg.llm.model,
        max_tokens=cfg.llm.max_tokens,
        temperature=cfg.llm.temperature,
        api_key=cfg.llm.api_key,
        timeout=cfg.llm.timeout,
    )

def to_config_overrides(cfg: AgememYAMLConfig) -> dict[str, Any]:
    """Produce a dict of runtime config overrides from YAML."""
    return {
        "DEFAULT_MODEL": cfg.llm.model,
        "DEFAULT_MAX_TOKENS": cfg.llm.max_tokens,
        "STM_TOKEN_LIMIT": cfg.memory.stm_token_limit,
        "ENABLE_SEMANTIC_SEARCH": cfg.memory.enable_semantic_search,
        # ... more fields
    }
```

---

## 7. The LLM Factory (`core/llm_factory.py`)

A separate, simple factory that creates LLM clients. It knows nothing about YAML — it takes a flat `LLMConfig` and produces an `LLMClient`.

```python
from dataclasses import dataclass
from openai import OpenAI

@dataclass
class LLMConfig:
    base_url: str = "http://localhost:8080"
    model: str = "gpt-4o-mini"
    max_tokens: int = 4096
    temperature: float = 0.7
    api_key: Optional[str] = None
    timeout: float = 300.0

class LLMClientFactory:
    def __init__(self, config: Optional[LLMConfig] = None):
        self._config = config or LLMConfig()

    def create(self) -> LLMClient:
        """Create an LLMClient from config."""
        api_key = self._get_api_key()
        base_url = self._normalize_base_url(self._config.base_url)

        openai_client = OpenAI(
            api_key=api_key,
            base_url=base_url,
        )
        return LLMClient(
            client=openai_client,
            default_model=self._config.model,
            default_temperature=self._config.temperature,
        )

    def _get_api_key(self) -> str:
        """Local endpoints skip auth; remote require API key."""
        is_local = "localhost" in self._config.base_url or \
                   "127.0.0.1" in self._config.base_url
        if is_local:
            return "not-needed"
        if not self._config.api_key:
            raise ValueError(
                f"API key required for remote endpoint: {self._config.base_url}"
            )
        return self._config.api_key

    def _normalize_base_url(self, url: str) -> str:
        """Ensure base_url ends with /v1 for OpenAI compatibility."""
        normalized = url.rstrip("/")
        if not normalized.endswith("/v1"):
            return f"{normalized}/v1"
        return normalized
```

Key design point: `_get_api_key()` handles the local-vs-remote distinction. Local llama.cpp instances don't need an API key. Remote APIs (OpenRouter, OpenAI, Groq) do. The factory encapsulates this logic.

---

## 8. The Runtime Config Dataclass (`core/config.py`)

This is the flat "bag of settings" consumed everywhere in the codebase. It has two purposes:

1. **Define every tunable threshold** with defaults and docstrings.
2. **Provide module-level constants** for the non-YAML path (backward compatibility).

```python
from dataclasses import dataclass

@dataclass
class MyAgentConfig:
    # ── LLM defaults ─────────────────────────────────
    DEFAULT_MODEL: str = "gpt-4o-mini"
    DEFAULT_MAX_TOKENS: int = 4096
    DEFAULT_TEMPERATURE: float = 0.7

    # ── Memory thresholds ────────────────────────────
    STM_TOKEN_LIMIT: int = 9000
    """Hard upper bound on tokens in the active context."""

    STM_WARNING_THRESHOLD: float = 0.75
    """Fraction of STM_TOKEN_LIMIT that triggers proactive summary."""

    # ── Semantic search ──────────────────────────────
    ENABLE_SEMANTIC_SEARCH: bool = True
    SEMANTIC_EMBEDDING_MODEL: str = "text-embedding-3-small"
    SEMANTIC_EMBEDDING_DIM: int = 1536

    # ── Trigger cadence ──────────────────────────────
    TRIGGER_EVERY_N_TURNS: int = 5
    """Every N turns the system forces a memory review cycle."""

DEFAULT_CONFIG = MyAgentConfig()
```

When a component needs a value, it reads `self._config.STM_WARNING_THRESHOLD`, not a hardcoded `0.75`. This is the **single most important habit** — no magic numbers in application code.

---

## 9. The Factory That Wires It Together (`core/factory.py`)

This is the conductor. It has multiple entry points, but the `from_yaml()` method is the canonical one for production:

```python
class OrchestratorFactory:
    @classmethod
    def from_yaml(
        cls,
        yaml_path: Optional[Path] = None,
        persist_dir: Optional[Path] = None,
        llm_override: Optional[dict] = None,
    ) -> Orchestrator:
        """Build from YAML config. The canonical production entry point."""

        # 1. Load and parse YAML
        cfg = load_config(yaml_path)

        # 2. Create main LLM from YAML section
        main_llm_config = to_llm_config(cfg)
        if llm_override:
            # Allow per-tenant or per-request overrides
            main_llm_config = LLMConfig(
                base_url=llm_override.get("base_url", main_llm_config.base_url),
                model=llm_override.get("model", main_llm_config.model),
                # ...
            )
        main_llm = LLMClientFactory(main_llm_config).create()

        # 3. Optionally create secondary LLM (learning scorer, judge, etc.)
        learning_scorer_llm = None
        if cfg.learning_scorer.enabled:
            try:
                ls_config = to_learning_scorer_llm_config(cfg)
                learning_scorer_llm = LLMClientFactory(ls_config).create()
            except ValueError:
                pass   # Graceful degradation if no API key

        # 4. Build runtime config with YAML overrides
        overrides = to_config_overrides(cfg)
        runtime_config = MyAgentConfig(**{
            **DEFAULT_CONFIG.__dict__,
            **overrides,
        })

        # 5. Resolve tool list from YAML flags
        tools = resolve_tool_list(cfg)

        # 6. Build and return
        return Orchestrator(
            llm=main_llm,
            config=runtime_config,
            learning_scorer_llm=learning_scorer_llm,
            tools=tools,
        )
```

The factory also provides `build()` for programmatic use (tests, evaluations) where you inject mocks directly without YAML.

---

## 10. Entry Points: API Server and REPL

### 10.1 FastAPI Server

```python
# api/app.py
from dotenv import load_dotenv
load_dotenv(override=True)  # Load .env before anything else

from core.yaml_config import load_config

_yaml_config = load_config()  # Load once at import time

def create_app() -> FastAPI:
    app = FastAPI()
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_yaml_config.server.cors_origins,
    )
    return app
```

Run it:
```bash
MYAPP_CONFIG=config.yaml uvicorn api.app:app
# or, if config.yaml is in project root:
uvicorn api.app:app
```

### 10.2 REPL / CLI

```python
# main.py
from core.factory import OrchestratorFactory

def main():
    orch = OrchestratorFactory.from_yaml()
    while True:
        user_input = input("> ")
        response = orch.chat(user_input)
        print(response)
```

### 10.3 Programmatic (Tests, Scripts)

```python
# tests/test_something.py
from core.factory import OrchestratorFactory
from core.llm_factory import LLMConfig, LLMClientFactory

# Inject a mock LLM directly — no YAML, no .env, no network
mock_config = LLMConfig(
    base_url="http://localhost:9999/v1",
    model="mock-model",
    api_key="not-needed",
)
mock_llm = MockLLMClient()
orch = OrchestratorFactory.build(
    llm_client=mock_llm,
    include_web_tools=False,
)
```

Three entry points, one factory. Each serves a different need:
- **`from_yaml()`** — production (API server, REPL)
- **`build()`** — tests, evaluations (inject mocks)
- **`from_config()`** — when config needs to be passed around as data (CLI tools)

---

## 11. The `.env` File

```bash
# .env — Secrets and local overrides. NEVER COMMIT.

# Main LLM
BASE_URL=https://openrouter.ai/api/v1
API_KEY=sk-or-v1-abc123...
BASE_MODEL=deepseek/deepseek-v4-flash
BASE_MAX_TOKENS=18000
BASE_TEMPERATURE=0.6

# Learning scorer (separate API key for cost control)
OPENROUTER_API_KEY=sk-or-v1-abc123...

# External services
ALPHA_VANTAGE_API_KEY=06KVMDD09SMQ79BF
TELEGRAM_BOT_TOKEN=8832757712:AAFlplQO...

# Email
IONOS_EMAIL=agent@example.com
IONOS_PASSWORD=app-password-here

# Overrides (override YAML defaults locally)
ENABLE_SEMANTIC_SEARCH=true
ENABLE_QUERY_EXPANSION=true
```

### `.env.example` (committed)

```bash
# .env.example — Template. Copy to .env and fill in your values.
# cp .env.example .env

BASE_URL=https://openrouter.ai/api/v1
API_KEY=your-api-key-here
BASE_MODEL=deepseek/deepseek-v4-flash
BASE_MAX_TOKENS=18000
BASE_TEMPERATURE=0.6

OPENROUTER_API_KEY=your-openrouter-key-here
ALPHA_VANTAGE_API_KEY=your-alpha-vantage-key-here
TELEGRAM_BOT_TOKEN=your-telegram-bot-token-here
IONOS_EMAIL=your-email@example.com
IONOS_PASSWORD=your-app-password-here
```

---

## 12. Common Operations

### 12.1 Add a New Model

Edit `config.yaml`:
```yaml
llm:
  model: "anthropic/claude-sonnet-4"   # changed from deepseek
```
Commit. Done. No env var changes needed.

### 12.2 Add a New Tunable Threshold

1. Add field to `MyAgentConfig`:
   ```python
   @dataclass
   class MyAgentConfig:
       NEW_THRESHOLD: float = 0.42
       """Controls how aggressively we deduplicate. Lower = more aggressive."""
   ```

2. Add to `config.yaml`:
   ```yaml
   memory:
     new_threshold: 0.42
   ```

3. Add to the memory section parser in `yaml_config.py`:
   ```python
   def _parse_memory(raw):
       s = raw.get("memory", {})
       return MemorySection(
           # ... existing fields
           new_threshold=_resolve_float(s.get("new_threshold"), "NEW_THRESHOLD", 0.42),
       )
   ```

4. Add to `to_config_overrides()`:
   ```python
   def to_config_overrides(cfg):
       return {
           # ... existing
           "NEW_THRESHOLD": cfg.memory.new_threshold,
       }
   ```

5. Use it in code:
   ```python
   if similarity > self._config.NEW_THRESHOLD:
       deduplicate()
   ```

### 12.3 Add a New Model Provider (LLM Section)

1. Add a new section to `config.yaml`:
   ```yaml
   judge_llm:
     enabled: true
     base_url: "https://api.groq.com/openai"
     model: "llama-3.1-70b-versatile"
     api_key: null       # → GROQ_API_KEY from .env
     max_tokens: 4096
     temperature: 0.0
   ```

2. Add a dataclass:
   ```python
   @dataclass
   class JudgeLLMSection:
       enabled: bool = False
       base_url: str = "https://api.groq.com/openai"
       model: str = "llama-3.1-70b-versatile"
       api_key: Optional[str] = None
       max_tokens: int = 4096
       temperature: float = 0.0
   ```

3. Add to `AgememYAMLConfig`:
   ```python
   @dataclass
   class AgememYAMLConfig:
       # ... existing
       judge_llm: JudgeLLMSection = field(default_factory=JudgeLLMSection)
   ```

4. Add a parser and wire it into `load_config()` and `from_yaml()`.

### 12.4 Override Per Deployment

Want staging to use a different model? Either:

**Option A — Environment override:**
```bash
BASE_MODEL=openai/gpt-4o-mini uvicorn api.app:app
```

**Option B — Separate config file:**
```bash
MYAPP_CONFIG=config.staging.yaml uvicorn api.app:app
```

---

## 13. What Not to Do

1. **Don't hardcode thresholds.** Every `0.75` in application code is a missed opportunity for configurability. Put it in `AgememConfig`.

2. **Don't put secrets in `config.yaml`.** `api_key: sk-abc123` in a committed file is a security incident.

3. **Don't create a second resolution layer.** The hierarchy is YAML → env → default. If you add a fourth source ("database config", "remote config service"), the mental model fractures.

4. **Don't merge unrelated sections.** If you have a `judge_llm:` section, it should have its own `base_url`, `model`, and `api_key` — not reuse the main `llm:` section. Different models may come from different providers with different keys.

5. **Don't skip the `.env.example`.** A new developer should be able to `cp .env.example .env`, fill in three keys, and run.

6. **Don't make the YAML loader do side effects.** `load_config()` reads a file and returns data. It doesn't create LLM clients, start services, or mutate global state.

7. **Don't forget type conversion.** YAML scalars are untyped. `_resolve_int` and `_resolve_bool` exist for a reason. `"9000"` from an env var is not `9000`.

---

## 14. Adapting This to Your Own Codebase

This pattern generalizes to any LLM agent codebase. Here is the minimum you need:

### Minimum Viable Implementation (5 files)

```
your_project/
├── config.yaml          # committed, structured config
├── .env                 # gitignored, secrets
├── .env.example         # committed, template
├── your_project/
│   ├── config.py        # AgememConfig dataclass (runtime thresholds)
│   ├── yaml_config.py   # YAML loader + typed sections + converters
│   ├── llm_factory.py   # LLMConfig + LLMClientFactory
│   └── factory.py       # YourOrchestratorFactory.from_yaml()
```

### Step-by-Step Adoption

**Step 1: Define your YAML schema.** What sections do you need? Write `config.yaml` first, even if nothing reads it yet. This forces you to decide what's configurable.

**Step 2: Write the typed dataclasses.** One per YAML section. Add resolution helpers.

**Step 3: Write the LLM factory.** Keep it simple — `LLMConfig` → `LLMClient`. Hide the local-vs-remote API key logic here.

**Step 4: Write the runtime config dataclass.** Every threshold that was previously a module-level constant or hardcoded number goes here.

**Step 5: Write the orchestrator factory.** `from_yaml()` wires everything together. `build()` for tests.

**Step 6: Wire the entry points.** Load `.env` at the top of your server entry point. Call `from_yaml()` once. Inject the result.

### When You Don't Need This Pattern

- A single-model, single-endpoint script with three env vars. Use `os.getenv()` and move on.
- A throwaway prototype that will never be deployed.
- A codebase with zero tunable thresholds (unlikely for any LLM agent).

### When This Pattern Pays Off

- **Multiple models**: main agent + judge + scorer + summarizer, each with different endpoints and API keys.
- **Multiple deployments**: staging, production, per-tenant, per-customer.
- **Frequent tuning**: you change `STM_TOKEN_LIMIT` from 6000 to 9000 and want a git log of when and why.
- **Team collaboration**: "what model is production using?" — one file to check.
- **Onboarding**: a new team member reads `config.yaml` and understands the system architecture.

---

## Reference Implementation

The full implementation lives in the AgeMem codebase:

| File | Lines | Key Insight |
|------|-------|-------------|
| `config.yaml` | 92 | Secrets are `null`; everything else is explicit |
| `core/yaml_config.py` | 397 | Type-safe section parsers with three-source resolution |
| `core/llm_factory.py` | 247 | Local-vs-remote API key logic encapsulated in factory |
| `core/config.py` | 287 | All thresholds in one dataclass with docstrings |
| `core/factory.py` | 259 | Three entry points; `from_yaml()` is canonical for production |
| `api/app.py` | 96 | Load `.env` first, then `load_config()` once at import time |
| `.env` | 27 | Secrets only; gitignored |
