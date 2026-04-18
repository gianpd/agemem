# AgeMem — Universal Memory Skill

> **Version:** 2.0.0
> **Protocol:** Agent Memory Interface (AMI)
> **Compatibility:** Any LLM agent with tool-use capability
> **Runtime:** Local | Remote | Embedded

---

## What Is AgeMem?

AgeMem is an **inference-only memory substrate** that gives any agent three superpowers:

1. **Short-Term Memory (STM)** — Context window management with overflow protection
2. **Long-Term Memory (LTM)** — Persistent storage with semantic retrieval
3. **Learning Feedback Loop** — Self-assessment drives what gets remembered

Unlike vector databases that just store, AgeMem **decides** what to remember using a hybrid architecture inspired by the AgeMem paper (Yu et al., 2026).

---

## The Core Promise

```
Any agent + AgeMem Skill = Agent that remembers, learns, and grows
```

No training required. No fine-tuning. Just plug in and remember.

---

## Quick Integration (30 Seconds)

### Step 1: Start the AgeMem Service

```bash
# Clone and start
git clone https://github.com/yourorg/agemem
cd agemem
uv pip install -e ".[ingest]"

# Start the memory server
uv run python -m agemem.server --port 7373
```

### Step 2: Connect Your Agent

Your agent calls AgeMem through standard HTTP tools:

```json
{
  "tool": "agemem_remember",
  "arguments": {
    "content": "User prefers Python over JavaScript",
    "importance": 0.8,
    "tags": ["preference", "python"]
  }
}
```

That's it. Your agent now has memory.

---

## Universal API Reference

### Core Operations

| Operation | Endpoint | Description |
|-----------|----------|-------------|
| `remember` | `POST /memory/remember` | Store something in LTM |
| `recall` | `POST /memory/recall` | Retrieve relevant memories |
| `chat` | `POST /memory/chat` | Full turn with STM+LTM management |
| `context` | `GET /memory/context` | Get current STM state |
| `stats` | `GET /memory/stats` | Get memory system health |

### 1. Remember (Store)

```http
POST /memory/remember
Content-Type: application/json

{
  "content": "The user's name is Nomi and they prefer concise answers",
  "importance": 0.85,
  "tags": ["user_profile", "preference"],
  "source": "conversation_turn_42"
}
```

**Response:**
```json
{
  "entry_id": "a7f3c8d2e1b0",
  "stored": true,
  "learning_score": 0.82,
  "ltm_position": 147
}
```

### 2. Recall (Retrieve)

```http
POST /memory/recall
Content-Type: application/json

{
  "query": "What does Nomi prefer?",
  "top_k": 5,
  "include_stale": false
}
```

**Response:**
```json
{
  "memories": [
    {
      "entry_id": "a7f3c8d2e1b0",
      "content": "The user's name is Nomi and they prefer concise answers",
      "relevance": 0.94,
      "access_count": 3,
      "last_accessed": "2026-03-13T14:22:01Z"
    }
  ],
  "query_expansion": ["Nomi preferences", "user likes", "communication style"]
}
```

### 3. Chat (Full Turn)

```http
POST /memory/chat
Content-Type: application/json

{
  "message": "Help me debug this Python function",
  "session_id": "sess_abc123",
  "context": {
    "user_preference": "concise",
    "expertise_level": "advanced"
  }
}
```

**Response:**
```json
{
  "response": "Looking at your function, the issue is...",
  "memories_injected": 3,
  "learning_score": 0.71,
  "operations": ["RETRIEVE", "SUMMARY"],
  "stm_utilization": "45%"
}
```

---

## Agent Integration Patterns

### Pattern A: Tool-Based (Recommended)

Your agent uses native tool calling to interact with AgeMem:

```python
# Your agent's tool definition
AGEMEM_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "agemem_remember",
            "description": "Store important information in long-term memory",
            "parameters": {
                "type": "object",
                "properties": {
                    "content": {"type": "string"},
                    "importance": {"type": "number", "minimum": 0, "maximum": 1},
                    "tags": {"type": "array", "items": {"type": "string"}}
                },
                "required": ["content"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "agemem_recall",
            "description": "Retrieve relevant memories before answering",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "top_k": {"type": "integer", "default": 3}
                },
                "required": ["query"]
            }
        }
    }
]
```

### Pattern B: Middleware Layer

AgeMem sits between your agent and the LLM:

```
User Message
    ↓
[AgeMem Middleware]
    ↓ Retrieves relevant memories
    ↓ Injects into context
    ↓
LLM API
    ↓
[AgeMem Middleware]
    ↓ Extracts learning signal
    ↓ Stores to LTM
    ↓
User Response
```

### Pattern C: Embedded Library

Direct Python import for custom agents:

```python
from agemem import MemoryOrchestrator

# Initialize
memory = MemoryOrchestrator(
    persist_dir="./my_agent_memory",
    stm_limit=6000,
    ltm_promote_threshold=0.65
)

# Use in your agent loop
while True:
    user_input = get_user_message()

    # AgeMem handles everything: retrieval, context management, storage
    response = memory.chat(user_input)

    send_to_user(response)
```

---

## The Three-Layer Architecture

AgeMem's power comes from its hybrid control system:

```
┌─────────────────────────────────────────────────────────────┐
│  Layer 3: Memory Agent (LLM-based)                         │
│  └─ Qualitative decisions: "Is this worth remembering?"    │
├─────────────────────────────────────────────────────────────┤
│  Layer 2: Learning Scorer (Self-assessment)                │
│  └─ Post-turn: "How much did I learn?" (0-1 score)         │
├─────────────────────────────────────────────────────────────┤
│  Layer 1: System Rules (Deterministic)                     │
│  └─ Threshold triggers: overflow protection, periodic ops  │
└─────────────────────────────────────────────────────────────┘
```

### How It Works

1. **Before every turn**: STM is checked, overflow is prevented, relevant LTM is retrieved
2. **During the turn**: Agent generates response with memory-augmented context
3. **After every turn**: Learning score is collected, LTM is updated if threshold met

---

## Configuration

### Environment Variables

```bash
# Required
AGEMEM_URL=http://localhost:7373          # AgeMem service endpoint

# Optional
AGEMEM_STM_LIMIT=6000                     # Context window limit
AGEMEM_LTM_THRESHOLD=0.65                 # Learning score threshold
AGEMEM_PROMOTE_EVERY_N=5                  # Review cadence
AGEMEM_PERSIST_DIR=./memory               # Storage location
```

### Per-Session Config

```json
{
  "session_config": {
    "stm_token_limit": 8000,
    "ltm_promote_threshold": 0.7,
    "enable_semantic_search": true,
    "query_expansion": true,
    "skill_detection": true
  }
}
```

---

## Advanced Features

### Semantic Search

Enable vector-based retrieval instead of token overlap:

```bash
# AgeMem service with semantic search
uv run python -m agemem.server \
  --semantic-search \
  --embedding-model sentence-transformers/all-MiniLM-L6-v2
```

#### Embedding Limitations

AgeMem uses **Qwen3-Embedding-0.6B** (1024-dim) with the following constraints:

| Limit | Value | Notes |
|-------|-------|-------|
| **Max text length** | 80,000 chars (~30k tokens) | Texts longer than this are truncated (head + tail) |
| **Max batch size** | 32 items | Larger batches are auto-chunked |
| **Batch memory** | ~512MB per chunk | Estimated GPU memory per batch |
| **Embedding dims** | 1024 float32 | ~4KB storage per embedding |
| **Model context** | 32k tokens | We truncate at ~30k for safety margin |

**Storage math**: Each LTM entry with embedding = content size + 4KB embedding. For 10k entries: ~40MB embedding storage.

**Tools that trigger embeddings** (indirectly):
- `remember` — embeds content for duplicate detection (semantic search enabled)
- `recall` — embeds query for semantic search
- `ingest_document` — may embed document chunks for corpus search
- Context-aware retrieval — embeds recent conversation turns

### Query Expansion

AgeMem automatically expands queries for better recall:

```
User: "What did Nomi want?"
Expanded: ["Nomi preferences", "Nomi requests", "user wants", "user needs"]
```

### Skill Detection

AgeMem can inject domain-specific skills into context:

```yaml
# corpus/my_skill.md
---
skill_name: Code Review
skill_triggers: ["review", "code", "PR", "pull request"]
skill_hint: "When reviewing code: check for security, performance, and style"
skill_priority: 10
---
```

### Document Ingestion

Feed AgeMem documents for persistent knowledge:

```bash
uv run agemem/ingest/ingest.py report.pdf research --labels research
```

---

## Use Cases

### Personal Assistant Agent

```python
# Agent remembers user preferences
memory.remember(
    content="User is vegetarian and allergic to peanuts",
    importance=0.95,
    tags=["diet", "allergy", "critical"]
)

# Later, when suggesting restaurants...
memories = memory.recall("restaurant preferences", top_k=3)
# → Automatically includes dietary restrictions
```

### Coding Agent

```python
# Agent remembers codebase patterns
memory.remember(
    content="This codebase uses dependency injection via @inject decorator",
    importance=0.8,
    tags=["pattern", "architecture", "python"]
)

# Later, when generating new code...
memories = memory.recall("how to structure services", top_k=5)
# → Retrieves DI patterns
```

### Research Agent

```python
# Agent builds knowledge graph over time
memory.remember(
    content="Paper arXiv:2401.12345 shows transformer attention degrades after 4k tokens",
    importance=0.9,
    tags=["paper", "transformer", "limitation"]
)

# Cross-reference later
memories = memory.recall("attention mechanism limitations", top_k=10)
```

### Multi-Agent System

```python
# Shared memory between agents
shared_memory = AgeMemClient(
    url="http://agemem-cluster:7373",
    namespace="team_alpha"
)

# Agent A stores insight
shared_memory.remember("The API has rate limit of 100/min", importance=0.9)

# Agent B retrieves it automatically
context = shared_memory.get_context_for("call the API")
# → Includes rate limit warning
```

---

## Protocol Specification

### The Remember Protocol

```
REMEMBER(content, importance, tags) → entry_id

Preconditions:
  - content.length > 0
  - 0.0 <= importance <= 1.0

Postconditions:
  - LTM contains new entry
  - Entry is searchable via recall()
  - Persistence is guaranteed (fsync)
```

### The Recall Protocol

```
RECALL(query, top_k) → [MemoryEntry]

Properties:
  - Relevance(query, result_i) >= Relevance(query, result_j) for i < j
  - Returns <= top_k results
  - Never returns deleted entries
  - Results include access metadata (for LRU promotion)
```

### The Context Protocol

```
GET_CONTEXT(user_message) → AugmentedContext

Guarantees:
  - Context size <= STM_TOKEN_LIMIT
  - Pinned messages are preserved
  - Relevant LTM is prepended
  - Skill hints are injected
  - LoopGuard prevents duplicate tool calls
```

---

## Error Handling

| Error | Code | Recovery |
|-------|------|----------|
| STM Overflow | `E1001` | Auto-summary triggered |
| LTM Full | `E1002` | LRU eviction |
| Service Unavailable | `E2001` | Retry with backoff |
| Invalid Importance | `E3001` | Clamp to [0,1] |

---

## Monitoring & Observability

### Metrics Endpoint

```http
GET /metrics
```

**Response:**
```json
{
  "stm": {
    "utilization_ratio": 0.67,
    "message_count": 12,
    "pinned_count": 2
  },
  "ltm": {
    "entry_count": 847,
    "avg_learning_score": 0.72,
    "search_latency_ms": 12
  },
  "operations": {
    "retrievals": 1543,
    "stores": 412,
    "summaries": 89
  }
}
```

### Trace Export

```http
GET /traces?session_id=sess_abc123
```

Complete audit trail of every memory operation.

---

## Deployment Options

### Option 1: Sidecar (Recommended)

AgeMem runs alongside your agent as a local service:

```yaml
# docker-compose.yml
services:
  my-agent:
    image: my-agent:latest
    environment:
      - AGEMEM_URL=http://agemem:7373

  agemem:
    image: agemem:latest
    volumes:
      - ./memory:/data
    ports:
      - "7373:7373"
```

### Option 2: Embedded

AgeMem runs in-process with your agent:

```python
from agemem import EmbeddedMemory

memory = EmbeddedMemory(persist_dir="./memory")
# No HTTP overhead, direct method calls
```

### Option 3: Shared Service

Multiple agents share one AgeMem instance:

```python
# Each agent has its own namespace
memory = AgeMemClient(
    url="http://agemem.internal:7373",
    namespace="agent_team_1"
)
```

---

## Migration from Other Systems

### From Vector DB (Pinecone, Weaviate, Chroma)

```python
# Export your vectors
old_memories = pinecone.query("*", top_k=10000)

# Import to AgeMem
for mem in old_memories:
    agemem.remember(
        content=mem.text,
        importance=mem.score,
        tags=mem.metadata.get("tags", [])
    )
```

### From Simple Chat History

```python
# Your existing chat history
history = load_chat_history()

# Feed into AgeMem
for turn in history:
    agemem.chat(turn.message)  # Automatic learning
```

---

## Philosophy

AgeMem is built on three principles:

1. **Memory is not storage** — It's selective, contextual, and evolving
2. **Learning is the signal** — What the agent finds novel gets remembered
3. **Inference-only** — No training loops, no fine-tuning, just intelligent prompting

> "The best memory system is the one that knows what to forget."

---

## Getting Started Checklist

- [ ] Start AgeMem service (`uv run python -m agemem.server`)
- [ ] Test connection (`curl http://localhost:7373/health`)
- [ ] Add remember/recall tools to your agent
- [ ] Set `AGEMEM_URL` in your agent's environment
- [ ] Test: Ask your agent something, then ask it to recall
- [ ] Monitor: Check `/metrics` to see memory operations
- [ ] Tune: Adjust thresholds based on your use case

---

## Version Compatibility

| AgeMem Version | Protocol | Breaking Changes |
|----------------|----------|------------------|
| 2.0.x | AMI 2.0 | None (current) |
| 1.9.x | AMI 1.9 | Deprecated sync API |
| 1.0.x | AMI 1.0 | Initial release |

---

## Support & Community

- **Issues:** https://github.com/yourorg/agemem/issues
- **Discussions:** https://github.com/yourorg/agemem/discussions
- **Discord:** https://discord.gg/agemem

---

## License

MIT — Use AgeMem in any agent, commercial or open source.

---

*AgeMem: Give your agent a memory.*
