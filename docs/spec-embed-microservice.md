# Embedding Microservice — Specification

**Version:** 1.0.0  
**Date:** 2026-05-18  
**Status:** Draft  
**Target stack:** Python 3.12+, FastAPI, Qwen3-Embedding-0.6B, FAISS, Docker

---

## 1. Overview

A standalone, single-purpose microservice that exposes a `/embed` HTTP endpoint. It takes arbitrary text, produces a normalized 1024-dimensional embedding using **AgeMem's own `EmbeddingModule`**, and (optionally) indexes the result in FAISS for later cosine-similarity search.

The service is a **thin, inference-only wrapper** around the same `memory/embedding.py` class that powers AgeMem's semantic retrieval pipeline. It runs in its own Docker container, is stateless across restarts (except for the optional FAISS index), and is designed for <10 000 vectors with exact (IndexFlatIP) cosine search.

### 1.1 Non-goals

- No multi-tenant isolation (this is a single-purpose embed service, not an API gateway).
- No persistent vector database (FAISS index lives in RAM only; optional disk persistence is out of scope for v1).
- No LLM calling, no orchestrator, no memory management — this is the embedding primitive, nothing else.
- No training, fine-tuning, or model serving beyond what `sentence-transformers` already provides.

---

## 2. Architecture

```
┌──────────────────────────────────────────────┐
│                   Docker                     │
│                                              │
│  ┌──────────┐     ┌─────────────────────┐    │
│  │ FastAPI  │────▶│  EmbeddingService    │    │
│  │  /embed  │     │                     │    │
│  │  /search │     │  EmbeddingModule    │    │
│  │  /health │     │  (Qwen3-Embedding)  │    │
│  │          │     │                     │    │
│  │          │     │  FAISS IndexFlatIP  │    │
│  │          │     │  (ram-only)         │    │
│  └──────────┘     └─────────────────────┘    │
│                                              │
│  Model: /models/Qwen3-Embedding-0.6B        │
│         (mounted volume or baked-in)         │
└──────────────────────────────────────────────┘
```

### 2.1 Module map

| Module | Source | Responsibility |
|--------|--------|----------------|
| `memory/embedding.py` | Reused from AgeMem (symlinked or vendored) | `EmbeddingModule` class — loads Qwen3-Embedding-0.6B, `embed_text()`, `embed_batch()` |
| `embedding_service.py` | **New** — the service layer | Thin wrapper: holds EmbeddingModule + FAISS index, exposes `embed()`, `add()`, `search()` |
| `app.py` | **New** — FastAPI entry point | HTTP routes, request/response validation, startup lifecycle |
| `schemas.py` | **New** — Pydantic models | `EmbedRequest`, `EmbedResponse`, `SearchRequest`, `SearchResponse` |

### 2.2 Dependency flow

```
app.py  ──▶  embedding_service.py  ──▶  memory/embedding.py
                   │
                   └──▶  FAISS (faiss-cpu)
```

No circular dependencies. No `core/config.py` or other AgeMem modules needed — the relevant threshold constants (`MAX_TEXT_CHARS`, `MAX_TEXT_TOKENS_ESTIMATE`, `MAX_BATCH_SIZE`) are either copied or imported directly from `memory/embedding.py`.

---

## 3. Endpoints

### 3.1 `POST /embed`

Produce a normalized embedding vector for a single text string.

**Request:**

```json
{
  "content": "The quick brown fox jumps over the lazy dog."
}
```

| Field | Type | Required | Constraints |
|-------|------|----------|-------------|
| `content` | `string` | Yes | 1–80 000 chars (~30k tokens max). Empty string returns a zero-vector. |

**Response (200):**

```json
{
  "content": "The quick brown fox jumps over the lazy dog.",
  "vec_embed": [0.0123, -0.0456, ..., 0.0789],
  "dim": 1024,
  "model": "Qwen/Qwen3-Embedding-0.6B"
}
```

| Field | Type | Description |
|-------|------|-------------|
| `content` | `string` | Echo of the input text (truncated if > 80k chars) |
| `vec_embed` | `float[]` | Normalized 1024-dimensional embedding (L2 norm ≈ 1.0) |
| `dim` | `int` | Embedding dimension (always 1024) |
| `model` | `string` | Model identifier for traceability |

**Error responses:**

| Status | Condition |
|--------|-----------|
| `400` | `content` missing, empty body, or text too long (> ~30k tokens) |
| `413` | Request body > 1 MB |
| `500` | Model not loaded, GPU OOM, or internal error |
| `503` | Model still loading (during startup warm-up window) |

**Truncation behavior:** Texts exceeding 80 000 characters are automatically truncated per `_truncate_text()` (75% head + 25% tail preservation). The endpoint returns HTTP 200 with the truncated embedding; the response `content` field reflects the truncated text.

### 3.2 `POST /embed/batch`

Produce embeddings for multiple texts in one call.

**Request:**

```json
{
  "contents": ["First text", "Second text", "..."],
  "add_to_index": false
}
```

| Field | Type | Required | Constraints |
|-------|------|----------|-------------|
| `contents` | `string[]` | Yes | 1–32 items |
| `add_to_index` | `boolean` | No (default `false`) | If `true`, stores each embedding in FAISS with the original text as metadata |

**Response (200):**

```json
{
  "embeddings": [
    {"content": "First text", "vec_embed": [...]},
    {"content": "Second text", "vec_embed": [...]}
  ],
  "dim": 1024,
  "count": 2
}
```

### 3.3 `POST /search`

Cosine-similarity search over the FAISS index.

**Request:**

```json
{
  "query": "What is semantic search?",
  "top_k": 5,
  "min_score": 0.5
}
```

| Field | Type | Required | Constraints |
|-------|------|----------|-------------|
| `query` | `string` | Yes | 1–80 000 chars |
| `top_k` | `int` | No (default `5`) | 1–50 |
| `min_score` | `float` | No (default `0.0`) | 0.0–1.0. Results with cosine similarity below this are excluded. |

**Response (200):**

```json
{
  "query": "What is semantic search?",
  "results": [
    {
      "content": "Semantic search uses embeddings to find meaning.",
      "score": 0.8723,
      "id": 42
    }
  ],
  "index_size": 1500,
  "top_k": 5,
  "min_score": 0.5
}
```

### 3.4 `GET /index/stats`

Return current FAISS index metadata.

```json
{
  "index_size": 1500,
  "dim": 1024,
  "index_type": "IndexFlatIP"
}
```

### 3.5 `POST /index/clear`

Empty the FAISS index. Returns `{"index_size": 0}`.

### 3.6 `GET /health`

```json
{
  "status": "ok",
  "model_loaded": true,
  "index_size": 1500
}
```

Returns `503` with `"model_loaded": false` if the model is still warming up.

---

## 4. Service Layer (`embedding_service.py`)

### 4.1 `EmbeddingService` class

```python
class EmbeddingService:
    """
    Thin service wrapper around EmbeddingModule + FAISS IndexFlatIP.

    Responsibilities:
    - Holds the singleton EmbeddingModule (lazy-loaded on first embed call)
    - Manages a FAISS IndexFlatIP for cosine similarity search (<10k vectors)
    - Thread-safe for concurrent read-only search (write lock on add/clear)
    """

    def __init__(self, model_cache_path: Path | None = None) -> None: ...
    def embed(self, content: str) -> tuple[str, np.ndarray]: ...
    def embed_batch(self, contents: list[str]) -> list[tuple[str, np.ndarray]]: ...
    def add_to_index(self, content: str, embedding: np.ndarray) -> int: ...
    def search(self, query: str, top_k: int = 5, min_score: float = 0.0) -> list[SearchResult]: ...
    def index_size(self) -> int: ...
    def clear_index(self) -> None: ...
    def is_ready(self) -> bool: ...
```

### 4.2 FAISS index design

- **Index type:** `faiss.IndexFlatIP` (inner product on normalized vectors = cosine similarity)
- **Dimension:** 1024
- **Target capacity:** < 10 000 vectors (exact search, no approximation)
- **Memory budget:** 10 000 × 1024 × 4 bytes ≈ 40 MB
- **Search latency:** < 1 ms for 10k vectors (single-threaded)
- **Thread safety:** `threading.Lock` guarding `add()` / `clear()`; `search()` is read-only and requires no lock after the index is built

### 4.3 Model lifecycle

1. On first `embed()` call, `EmbeddingModule` lazy-loads the model from `~/.cache/agemem/models/hub`.
2. Loading takes 2–10 seconds depending on hardware (CPU-only or GPU).
3. Once loaded, the model stays in memory for the lifetime of the container.
4. Startup script (`preload_model.py`) can warm up the model before accepting traffic (optional, controlled by `WARMUP_ON_STARTUP` env var).

---

## 5. Request/Response Schemas (`schemas.py`)

```python
from pydantic import BaseModel, Field

class EmbedRequest(BaseModel):
    content: str = Field(..., min_length=0, max_length=80_000)

class EmbedResponse(BaseModel):
    content: str
    vec_embed: list[float]
    dim: int = 1024
    model: str = "Qwen/Qwen3-Embedding-0.6B"

class BatchEmbedRequest(BaseModel):
    contents: list[str] = Field(..., min_length=1, max_length=32)
    add_to_index: bool = False

class BatchEmbedItem(BaseModel):
    content: str
    vec_embed: list[float]

class BatchEmbedResponse(BaseModel):
    embeddings: list[BatchEmbedItem]
    dim: int = 1024
    count: int

class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=80_000)
    top_k: int = Field(default=5, ge=1, le=50)
    min_score: float = Field(default=0.0, ge=0.0, le=1.0)

class SearchResult(BaseModel):
    content: str
    score: float
    id: int

class SearchResponse(BaseModel):
    query: str
    results: list[SearchResult]
    index_size: int
    top_k: int
    min_score: float

class IndexStatsResponse(BaseModel):
    index_size: int
    dim: int = 1024
    index_type: str = "IndexFlatIP"

class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    index_size: int
```

---

## 6. Docker Configuration

### 6.1 Dockerfile

```
FROM python:3.12-slim

WORKDIR /app

# System deps for FAISS (no GPU by default)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Python deps
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Application code
COPY memory/embedding.py memory/
COPY embedding_service.py .
COPY schemas.py .
COPY app.py .
COPY preload_model.py .

# Model cache volume mount point
RUN mkdir -p /models/hub

ENV HF_HOME=/models
ENV HF_HUB_CACHE=/models/hub
ENV TRANSFORMERS_CACHE=/models/hub
ENV HF_HUB_OFFLINE=1
ENV TRANSFORMERS_OFFLINE=1

EXPOSE 8000

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
```

### 6.2 `requirements.txt`

```
fastapi>=0.115.0
uvicorn[standard]>=0.32.0
sentence-transformers>=3.0.0
faiss-cpu>=1.9.0
numpy>=1.26.0,<3.0.0
torch>=2.4.0
pydantic>=2.0.0
```

### 6.3 Running

```bash
# Build
docker build -t agemem-embed .

# Run — model mounted from host cache
docker run -p 8000:8000 \
  -v ~/.cache/agemem/models:/models \
  agemem-embed

# Run — model baked into image (larger image, no volume needed)
docker build -t agemem-embed-baked --build-arg BAKE_MODEL=1 .

# Run — with GPU (requires nvidia-container-toolkit)
docker run --gpus all -p 8000:8000 agemem-embed

# Run — with model warmup on startup
docker run -p 8000:8000 \
  -v ~/.cache/agemem/models:/models \
  -e WARMUP_ON_STARTUP=true \
  agemem-embed
```

### 6.4 Environment variables

| Variable | Default | Description |
|----------|---------|-------------|
| `HF_HOME` | `/models` | HuggingFace cache root |
| `HF_HUB_OFFLINE` | `1` | Offline mode — must pre-download model |
| `WARMUP_ON_STARTUP` | `false` | Preload model before accepting traffic |
| `MAX_INDEX_SIZE` | `10000` | Maximum FAISS index entries |
| `LOG_LEVEL` | `INFO` | Python logging level |
| `HOST` | `0.0.0.0` | Uvicorn bind address |
| `PORT` | `8000` | Uvicorn port |

---

## 7. Model Pre-warming

### 7.1 Offline model download

The model must be downloaded **before** running the container (since `HF_HUB_OFFLINE=1`):

```bash
# Run once from the AgeMem project root (requires internet)
python scripts/preload_model.py

# This downloads Qwen3-Embedding-0.6B to ~/.cache/agemem/models/hub
```

Alternatively, bake the model into the image (adds ~1.2 GB):

```dockerfile
# In Dockerfile, add:
RUN python -c "from sentence_transformers import SentenceTransformer; \
    SentenceTransformer('Qwen/Qwen3-Embedding-0.6B', trust_remote_code=True, \
    cache_folder='/models')"
```

### 7.2 Startup warm-up

When `WARMUP_ON_STARTUP=true`, the FastAPI startup event loads the model so the first request is not slow:

```python
@app.on_event("startup")
async def startup_warmup():
    if os.getenv("WARMUP_ON_STARTUP", "false").lower() == "true":
        service.is_ready()  # triggers lazy model load
```

The `/health` endpoint returns `503` until `model_loaded == true`.

---

## 8. Acceptance Criteria

### AC-1: Embed endpoint returns correct shape

**Given** the service is running  
**When** `POST /embed` with `{"content": "Hello world"}`  
**Then** response is HTTP 200, `vec_embed` is a 1024-element float list, `dim == 1024`, and `np.linalg.norm(vec_embed)` ≈ 1.0 (± 0.001).

### AC-2: Same text produces deterministic output

**Given** the service is running  
**When** `POST /embed` with the same `content` twice  
**Then** both `vec_embed` arrays are bit-identical.

### AC-3: Cosine similarity works on FAISS index

**Given** the index contains two entries added via `/embed/batch` with `add_to_index: true`  
**When** `POST /search` with a query semantically similar to one entry  
**Then** that entry scores higher (cosine similarity > 0.7) than the unrelated entry.

### AC-4: Empty string returns zero vector

**Given** the service is running  
**When** `POST /embed` with `{"content": ""}`  
**Then** `vec_embed` is all zeros (1024 elements), HTTP 200.

### AC-5: Long text is safely truncated

**Given** a text of 100 000 characters  
**When** `POST /embed` with that `content`  
**Then** HTTP 200, `content` in response is ≤ 80 000 chars, embedding shape is still (1024,).

### AC-6: Invalid input returns 400

**Given** the service is running  
**When** `POST /embed` with `{}` (no `content` field)  
**Then** HTTP 400 with a descriptive error message.

### AC-7: Health endpoint reflects model readiness

**Given** the service has just started and `WARMUP_ON_STARTUP=false`  
**When** `GET /health` before any `/embed` call  
**Then** `model_loaded == false` and HTTP 503.  
**After** first `/embed` call, `GET /health` returns `model_loaded == true` and HTTP 200.

### AC-8: Batch respects max size

**Given** the service is running  
**When** `POST /embed/batch` with 33+ items  
**Then** HTTP 400 with "Maximum 32 items per batch".

### AC-9: FAISS index under 10k vectors returns exact results

**Given** 5 000 indexed entries  
**When** `POST /search` with a query vector identical to entry #42  
**Then** entry #42 is rank 1 with score ≥ 0.999.

### AC-10: `/index/clear` empties the index

**Given** a FAISS index with entries  
**When** `POST /index/clear`  
**Then** subsequent `GET /index/stats` returns `index_size: 0`.

---

## 9. File Layout

```
embed-microservice/
├── app.py                    # FastAPI app, routes, startup logic
├── embedding_service.py      # EmbeddingService class (FAISS + EmbeddingModule)
├── schemas.py                # Pydantic request/response models
├── preload_model.py          # Model download script (reused from AgeMem)
├── memory/
│   └── embedding.py          # Symlink or copy of AgeMem's memory/embedding.py
├── requirements.txt
├── Dockerfile
├── docker-compose.yml        # Optional: for multi-service orchestration
├── .dockerignore
└── README.md                 # Quickstart guide
```

### 9.1 Symlink strategy for `memory/embedding.py`

To avoid code duplication, the Docker context should include a **symlink** to the canonical source:

```bash
cd embed-microservice
ln -s ../memory/embedding.py memory/embedding.py
```

If the microservice repo is separate from AgeMem, vendoring a copy is acceptable (MIT license allows this). Keep the file header intact.

---

## 10. Testing Strategy

| Test Type | Scope | Tool |
|-----------|-------|------|
| Unit — `EmbeddingService` | `embed()`, `embed_batch()`, `add_to_index()`, `search()` | `pytest` with `unittest.mock` for `EmbeddingModule` |
| Integration — `/embed` | Full HTTP request → embedding response | `httpx.AsyncClient` + `pytest-asyncio` |
| Integration — `/search` | Add entries → search → verify ranking | `httpx.AsyncClient` |
| Smoke — container | `docker run` → curl `/health` → curl `/embed` | Shell script or `docker-compose` healthcheck |
| Load — 10k index | Populate 10k entries → verify search latency < 5ms | `pytest-benchmark` or `wrk` |

Tests must run **offline** (no network) by mocking or pre-loading the model.

---

## 11. Performance Budgets

| Metric | Target | Notes |
|--------|--------|-------|
| Cold start (model load) | < 15 s (CPU) / < 5 s (GPU) | One-time cost |
| `/embed` latency (single, warm) | < 50 ms (CPU) / < 10 ms (GPU) | For text up to 8 000 chars |
| `/embed/batch` latency (32 items, warm) | < 500 ms (CPU) / < 100 ms (GPU) | |
| `/search` latency (10k index) | < 5 ms | Exact search on IndexFlatIP |
| Memory (idle, model loaded) | < 2.5 GB | Qwen3-0.6B ≈ 1.2 GB + FAISS + overhead |
| Memory (+ 10k index) | < 2.6 GB | Index adds ~40 MB |

---

## 12. References

- `/opt/agemem/memory/embedding.py` — canonical `EmbeddingModule` implementation (this codebase)
- `/opt/agemem/memory/prezziari_search.py` — FAISS IndexFlatIP pattern to follow (this codebase)
- `/opt/agemem/api/v1/embed.py` — existing embed endpoint (prezziari-specific, not a generic embed microservice)
- `/opt/agemem/scripts/preload_model.py` — model download script
- Qwen3-Embedding-0.6B: [HuggingFace model card](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B)
