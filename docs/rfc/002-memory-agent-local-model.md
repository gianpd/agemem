# RFC-002: MemoryAgent Local Model Support

**Status:** Draft
**Author:** AgeMem Team
**Date:** 2026-03-21
**Related:** RFC-001 (ToolExecutor extraction), MEMORY_AGENT_MODEL configuration

---

## 1. Summary

Enable MemoryAgent to run entirely on local LLM models (via llama.cpp/Ollama) without requiring external API calls, reducing latency and eliminating external dependencies for memory operations.

---

## 2. Problem Statement

Currently, MemoryAgent uses hardcoded external model references:

```python
# core/config.py:178
MEMORY_AGENT_MODEL: str = "kimi-k2.5"
LEARNING_SCORER_MODEL: str = "google/gemini-3-flash-preview"
```

When the main orchestrator runs on local llama.cpp, MemoryAgent still attempts to call these external models, causing:
- **Latency**: Network round-trips for every memory evaluation
- **Cost**: External API usage for internal memory operations
- **Reliability**: Failures when offline or rate-limited
- **Inconsistency**: Different model behavior between main agent and memory sub-agent

### Current Architecture Flow

```
┌─────────────────┐     ┌──────────────────┐     ┌─────────────────┐
│   Main Agent    │────▶│  MemoryTrigger   │────▶│   MemoryAgent   │
│ (local llama.cpp)│     │    Engine        │     │ (external API)  │
└─────────────────┘     └──────────────────┘     └─────────────────┘
                                                          │
                                                          ▼
                                                   ┌──────────────┐
                                                   │  LTM Store   │
                                                   └──────────────┘
```

---

## 3. Goals

### Primary Goals
1. MemoryAgent can use the **same local model** as the main agent
2. MemoryAgent can use a **different local model** (e.g., smaller/faster)
3. Zero external API calls when running in "local-only" mode
4. Backward compatibility with existing external model configurations

### Secondary Goals
5. Support model-specific JSON mode handling for local models
6. Enable fine-tuned local models optimized for memory classification
7. Reduce memory evaluation latency to <500ms

---

## 4. Non-Goals

- Changing the MemoryAgent decision logic or output schema
- Replacing SystemRules (heuristic layer) with LLM-based rules
- Supporting non-OpenAI-compatible local backends

---

## 5. Proposed Architecture

### 5.1 Unified Local/Remote Model Configuration

Introduce a flexible model resolver that treats local and remote models uniformly:

```python
# core/model_resolver.py (NEW)
class ModelResolver:
    """Resolves model names to LLMClient configurations."""

    def resolve(self, model_name: str) -> ModelEndpoint:
        """
        Resolve model name to endpoint configuration.

        Examples:
        - "qwen3.5-9b" → local endpoint (http://localhost:8080)
        - "kimi-k2.5" → external endpoint (https://api.anthropic.com)
        - "local://mistral-7b" → explicit local
        - "openai://gpt-4o" → explicit external
        """
```

### 5.2 Updated Architecture Flow

```
┌─────────────────┐     ┌──────────────────┐     ┌─────────────────┐
│   Main Agent    │────▶│  MemoryTrigger   │────▶│   MemoryAgent   │
│ (local llama.cpp)│     │    Engine        │     │ (local/remote)  │
└─────────────────┘     └──────────────────┘     └─────────────────┘
         │                                              │
         │         ┌─────────────────────┐              │
         └────────▶│   Model Resolver    │◀─────────────┘
                   │ (local priority)    │
                   └─────────────────────┘
```

### 5.3 Configuration Schema

```python
# core/config.py
@dataclass
class AgememConfig:
    # ... existing config ...

    # NEW: Model endpoint registry
    MODEL_ENDPOINTS: Dict[str, ModelEndpoint] = field(default_factory=dict)

    # UPDATED: Default to local model names
    MEMORY_AGENT_MODEL: str = "qwen3.5-9b"  # Changed from "kimi-k2.5"
    LEARNING_SCORER_MODEL: str = "qwen3.5-9b"  # Changed from external

    # NEW: Local model priority flag
    LOCAL_MODEL_PRIORITY: bool = True

    # NEW: MemoryAgent-specific local model (optional override)
    MEMORY_AGENT_LOCAL_MODEL: Optional[str] = None  # e.g., "qwen3-4b-instruct"
    MEMORY_AGENT_LOCAL_URL: Optional[str] = None    # e.g., "http://localhost:8081"
```

### 5.4 Environment Variable Interface

```bash
# Option 1: Use main local model for everything
export BASE_URL="http://localhost:8080"
export BASE_MODEL="qwen3.5-9b"
export MEMORY_AGENT_MODEL="qwen3.5-9b"  # Same as main
export LEARNING_SCORER_MODEL="qwen3.5-9b"

# Option 2: Separate local model for MemoryAgent
export BASE_URL="http://localhost:8080"
export BASE_MODEL="qwen3.5-9b"
export MEMORY_AGENT_LOCAL_URL="http://localhost:8081"
export MEMORY_AGENT_LOCAL_MODEL="qwen3-4b-instruct"
export MEMORY_AGENT_MODEL="local://qwen3-4b-instruct"

# Option 3: Mixed mode (main local, MemoryAgent external)
export BASE_URL="http://localhost:8080"
export BASE_MODEL="qwen3.5-9b"
export MEMORY_AGENT_MODEL="kimi-k2.5"  # External fallback
export MEMORY_AGENT_FALLBACK_TO_EXTERNAL="true"
```

---

## 6. Implementation Plan

### Phase 1: Model Resolver (Week 1)

1. **Create `core/model_resolver.py`**
   - Parse model names with URI scheme support (`local://`, `http://`, `openai://`)
   - Resolve to endpoint configuration
   - Handle fallback chains

2. **Update `core/config.py`**
   - Add `MODEL_ENDPOINTS` registry
   - Update default `MEMORY_AGENT_MODEL` to be env-driven
   - Add `MEMORY_AGENT_LOCAL_*` overrides

### Phase 2: LLMClient Enhancement (Week 1-2)

1. **Update `agents/llm_client.py`**
   - Support multiple base URLs (main + memory agent)
   - Add endpoint selection based on model name
   - Maintain backward compatibility

```python
class LLMClient:
    def __init__(
        self,
        primary_client: Any,           # Main model endpoint
        memory_client: Optional[Any] = None,  # Optional MemoryAgent endpoint
        model_resolver: Optional[ModelResolver] = None,
        # ... existing params ...
    ):
```

2. **Add `agents/memory_llm_client.py` (Optional)**
   - Specialized client for MemoryAgent with retry logic
   - JSON mode optimization for local models

### Phase 3: MemoryAgent Integration (Week 2)

1. **Update `agents/memory_agent.py`**
   - Accept optional dedicated LLMClient
   - Use model resolver for endpoint selection
   - Add local model JSON handling

2. **Update `triggers/memory_trigger_engine.py`**
   - Pass correct LLMClient to MemoryAgent
   - Support different clients for main vs memory operations

### Phase 4: Testing & Validation (Week 3)

1. **Unit Tests**
   - Model resolver tests
   - Local model endpoint selection
   - Fallback behavior

2. **Integration Tests**
   - End-to-end local-only mode
   - Mixed local/external configuration
   - Performance benchmarks

3. **Documentation**
   - Update README with local model setup
   - Add configuration examples
   - Performance comparison guide

---

## 7. Detailed Design

### 7.1 Model Resolution Logic

```python
# core/model_resolver.py

class ModelEndpoint:
    """Configuration for a model endpoint."""
    name: str
    base_url: str
    api_key: Optional[str]
    timeout: float
    is_local: bool


class ModelResolver:
    """Resolves model identifiers to endpoints."""

    LOCAL_SCHEMES = {"local", "ollama", "llamacpp"}
    REMOTE_SCHEMES = {"openai", "anthropic", "kimi"}

    def __init__(self, config: AgememConfig):
        self._config = config
        self._endpoints: Dict[str, ModelEndpoint] = {}
        self._register_default_endpoints()

    def resolve(self, model_id: str) -> ModelEndpoint:
        """
        Resolve model identifier to endpoint.

        Priority:
        1. Explicit URI scheme (local://, openai://)
        2. Registered endpoint match
        3. LOCAL_MODEL_PRIORITY flag check
        4. Default to external (backward compatibility)
        """
        # Parse URI scheme
        if "://" in model_id:
            scheme, name = model_id.split("://", 1)
            if scheme in self.LOCAL_SCHEMES:
                return self._get_local_endpoint(name)
            elif scheme in self.REMOTE_SCHEMES:
                return self._get_external_endpoint(name)

        # Check if model is registered
        if model_id in self._endpoints:
            return self._endpoints[model_id]

        # Apply local priority logic
        if self._config.LOCAL_MODEL_PRIORITY:
            local_match = self._find_local_model(model_id)
            if local_match:
                return local_match

        # Default: assume external OpenAI-compatible
        return self._get_external_endpoint(model_id)

    def _get_local_endpoint(self, model_name: str) -> ModelEndpoint:
        """Get local llama.cpp/Ollama endpoint."""
        return ModelEndpoint(
            name=model_name,
            base_url=self._config.BASE_URL,  # http://localhost:8080
            api_key="dummy",
            timeout=60.0,
            is_local=True,
        )
```

### 7.2 MemoryAgent Factory

```python
# agents/memory_agent_factory.py (NEW)

class MemoryAgentFactory:
    """Factory for creating MemoryAgent with appropriate LLMClient."""

    @staticmethod
    def create(
        config: AgememConfig,
        primary_llm: LLMClient,
        model_resolver: Optional[ModelResolver] = None,
    ) -> MemoryAgent:
        """
        Create MemoryAgent with correct LLM configuration.

        Logic:
        1. If MEMORY_AGENT_LOCAL_URL is set, create dedicated local client
        2. If model_resolver says model is local, use primary_llm
        3. Otherwise, create external client for MEMORY_AGENT_MODEL
        """
        resolver = model_resolver or ModelResolver(config)

        # Check for dedicated local MemoryAgent model
        if config.MEMORY_AGENT_LOCAL_URL:
            local_client = OpenAI(
                base_url=config.MEMORY_AGENT_LOCAL_URL,
                api_key="dummy",
            )
            memory_llm = LLMClient(
                client=local_client,
                default_model=config.MEMORY_AGENT_LOCAL_MODEL or config.MEMORY_AGENT_MODEL,
            )
            return MemoryAgent(llm=memory_llm, config=config)

        # Resolve the model
        model_id = config.MEMORY_AGENT_MODEL
        endpoint = resolver.resolve(model_id)

        if endpoint.is_local:
            # Use same client as main agent (already configured for local)
            return MemoryAgent(llm=primary_llm, config=config)
        else:
            # Need external client
            external_client = OpenAI(
                base_url=endpoint.base_url,
                api_key=endpoint.api_key or os.getenv("ORACLE_API_KEY"),
            )
            memory_llm = LLMClient(
                client=external_client,
                default_model=model_id,
            )
            return MemoryAgent(llm=memory_llm, config=config)
```

### 7.3 Configuration Examples

**Full Local Setup:**
```python
config = AgememConfig(
    # Main agent
    DEFAULT_MODEL="qwen3.5-9b",

    # MemoryAgent (same local model)
    MEMORY_AGENT_MODEL="qwen3.5-9b",
    LEARNING_SCORER_MODEL="qwen3.5-9b",

    # All local
    LOCAL_MODEL_PRIORITY=True,
)

# Single LLMClient for everything
llm = LLMClient(
    client=OpenAI(base_url="http://localhost:8080", api_key="dummy"),
    default_model="qwen3.5-9b",
)

memory_agent = MemoryAgent(llm=llm, config=config)
```

**Hybrid Setup:**
```python
config = AgememConfig(
    DEFAULT_MODEL="qwen3.5-9b",  # Main agent local
    MEMORY_AGENT_MODEL="qwen3-4b-instruct",  # Smaller local model
    MEMORY_AGENT_LOCAL_URL="http://localhost:8081",  # Different server
)

# Main LLMClient
main_llm = LLMClient(
    client=OpenAI(base_url="http://localhost:8080", api_key="dummy"),
    default_model="qwen3.5-9b",
)

# MemoryAgent with dedicated client via factory
memory_agent = MemoryAgentFactory.create(config, main_llm)
```

---

## 8. Performance Considerations

### 8.1 Latency Targets

| Configuration | Expected Latency | Notes |
|--------------|------------------|-------|
| External API | 1-3s | Network round-trip + queueing |
| Local (same model) | 200-500ms | Reuse existing connection |
| Local (dedicated small) | 100-300ms | Smaller model, optimized for memory ops |

### 8.2 Resource Usage

- **Same model**: No additional RAM/VRAM (reuse main model)
- **Dedicated small model**: +2-4GB RAM for 4B parameter model
- **Connection pooling**: Reuse HTTP connections to local server

### 8.3 Fallback Strategy

When local model fails (OOM, timeout, etc.):

```python
class MemoryAgent:
    def review(self, ...):
        try:
            return self._review_with_local(...)
        except LLMError as e:
            if self._config.MEMORY_AGENT_FALLBACK_TO_EXTERNAL:
                logger.warning(f"Local model failed: {e}, falling back to external")
                return self._review_with_external(...)
            raise
```

---

## 9. Migration Path

### 9.1 Backward Compatibility

Existing configurations continue to work:

```python
# Old config (still works)
MEMORY_AGENT_MODEL="kimi-k2.5"
# → Uses external API as before
```

### 9.2 Migration Steps for Local Usage

1. **Update environment variables:**
   ```bash
   export MEMORY_AGENT_MODEL="qwen3.5-9b"
   export LEARNING_SCORER_MODEL="qwen3.5-9b"
   export LOCAL_MODEL_PRIORITY="true"
   ```

2. **Or update code:**
   ```python
   config = AgememConfig(
       MEMORY_AGENT_MODEL="qwen3.5-9b",
       LOCAL_MODEL_PRIORITY=True,
   )
   ```

3. **Verify local usage:**
   Check logs for endpoint URLs in MemoryAgent calls.

---

## 10. Testing Strategy

### 10.1 Unit Tests

```python
# tests/test_model_resolver.py
def test_resolve_local_scheme():
    resolver = ModelResolver(config)
    endpoint = resolver.resolve("local://qwen3.5-9b")
    assert endpoint.is_local
    assert endpoint.base_url == "http://localhost:8080"

def test_resolve_external_fallback():
    resolver = ModelResolver(config_with_local_priority=False)
    endpoint = resolver.resolve("kimi-k2.5")
    assert not endpoint.is_local
```

### 10.2 Integration Tests

```python
# tests/test_memory_agent_local.py
@pytest.mark.local_model
async def test_memory_agent_local_endpoint():
    """Verify MemoryAgent calls local endpoint."""
    config = AgememConfig(
        MEMORY_AGENT_MODEL="qwen3.5-9b",
        BASE_URL="http://localhost:8080",
    )

    with mock_llm_server("http://localhost:8080") as server:
        agent = MemoryAgentFactory.create(config, primary_llm)
        agent.review(...)

        assert server.requests[0].url.startswith("http://localhost:8080")
```

### 10.3 Performance Tests

```python
# tests/test_memory_agent_performance.py
def test_memory_agent_latency_under_500ms():
    """Benchmark MemoryAgent with local model."""
    # ... latency assertions ...
```

---

## 11. Risks and Mitigations

| Risk | Likelihood | Impact | Mitigation |
|------|-----------|--------|------------|
| Local model JSON parsing errors | Medium | Medium | Robust JSON extraction with fallbacks (already implemented) |
| Memory pressure from dual models | Low | High | Clear error messages, fallback to single model |
| Different decision quality | Medium | Medium | Eval benchmarks comparing local vs external |
| Configuration complexity | Low | Low | Sensible defaults, clear examples |

---

## 12. Future Work

- Fine-tuned local models specifically for memory classification
- Quantized model variants (INT4/INT8) for faster inference
- Model caching and warm-start optimization
- Dynamic model selection based on context complexity

---

## 13. References

- RFC-001: ToolExecutor Extraction
- `agents/memory_agent.py`: Current MemoryAgent implementation
- `core/config.py`: Configuration dataclass
- `agents/llm_client.py`: LLM abstraction layer

---

## Appendix A: Configuration Cheat Sheet

```bash
# Scenario 1: Everything local (same model)
export BASE_URL="http://localhost:8080"
export BASE_MODEL="qwen3.5-9b"
export MEMORY_AGENT_MODEL="qwen3.5-9b"
export LEARNING_SCORER_MODEL="qwen3.5-9b"

# Scenario 2: Everything local (dedicated small memory model)
export BASE_URL="http://localhost:8080"
export BASE_MODEL="qwen3.5-9b"
export MEMORY_AGENT_LOCAL_URL="http://localhost:8081"
export MEMORY_AGENT_LOCAL_MODEL="qwen3-4b-instruct"
export MEMORY_AGENT_MODEL="local://qwen3-4b-instruct"

# Scenario 3: Mixed (main local, memory external)
export BASE_URL="http://localhost:8080"
export BASE_MODEL="qwen3.5-9b"
export MEMORY_AGENT_MODEL="kimi-k2.5"
export ORACLE_API_KEY="..."
```

---

**End of RFC**
