# OCR Vision Pipeline — Complete Reference

**Last updated**: 2026-06-22  
**Scope**: Full pipeline from raw PDF → OCR extraction → embedding → search API → quality validation

---

## Pipeline Overview

```
PDF File (.PDF)
    │
    ▼
┌──────────────────────────────────────────────────────────────┐
│  ocr_document.py           ← LightOnOCR-2-1B VLM via vLLM   │
│  scripts/ocr_document.py                                     │
│  Output: *_ocr.json (pages[] with Markdown text)             │
└──────────────────────────────────────────────────────────────┘
    │
    ▼
┌──────────────────────────────────────────────────────────────┐
│  prezziario_embed.py        ← Parse JSON → clean → embed    │
│  scripts/prezziario_embed.py                                 │
│  Output: *.parquet (tariff_code, description, unit, price,   │
│           text_vector[1024])                                  │
└──────────────────────────────────────────────────────────────┘
    │
    ▼
┌──────────────────────────────────────────────────────────────┐
│  analyze_prezziario.py      ← Validate parquet quality       │
│  scripts/analyze_prezziario.py                               │
│  Checks: structural, codes, descriptions, units, prices,     │
│          embeddings, semantic alignment, lineage             │
└──────────────────────────────────────────────────────────────┘
    │
    ▼
┌──────────────────────────────────────────────────────────────┐
│  prezziari_search.py         ← FAISS cosine similarity       │
│  memory/prezziari_search.py                                  │
│  Used by: api/v1/embed.py (REST endpoint)                    │
│  Consumer: orchestrator, LLM tool calls                      │
└──────────────────────────────────────────────────────────────┘
    │
    ▼
┌──────────────────────────────────────────────────────────────┐
│  embed_document.py           ← Generic doc embedding         │
│  scripts/embed_document.py   (sibling, not prezziari-specific)│
│  Pipeline: parse → chunk → embed → sqlite-vec                │
└──────────────────────────────────────────────────────────────┘
```

---

## File Map

### 1. Core Pipeline Scripts

| File | Role | Lines |
|------|------|-------|
| `scripts/ocr_document.py` | PDF → PNG → LightOnOCR VLM → JSON output | ~782 |
| `scripts/prezziario_embed.py` | OCR JSON → clean records → embed → Parquet | ~636 |
| `scripts/analyze_prezziario.py` | Validate Parquet quality (8 axes) | ~720 |
| `scripts/benchmark_pdf_to_image.py` | Benchmark pypdfium2 vs pdf2image rendering | ~1047 |
| `scripts/embed_document.py` | Generic doc → chunk → embed → sqlite-vec (sibling) | ~646 |

### 2. Infrastructure Scripts

| File | Role | Lines |
|------|------|-------|
| `scripts/start_ocr_server.sh` | Start LightOnOCR vLLM server (port 8011) | ~103 |
| `.venv/bin/vllm` | vLLM backend (installed dependency) | — |

### 3. Search & API Layer

| File | Role | Lines |
|------|------|-------|
| `memory/prezziari_search.py` | FAISS IndexFlatIP searcher, singleton pattern | ~213 |
| `memory/embedding.py` | Qwen3-Embedding-0.6B model wrapper, batching, OOM protection | ~394 |
| `api/v1/embed.py` | FastAPI `POST /embed` endpoint wrapping `PrezziariSearcher` | ~57 |
| `api/v1/schemas.py` | Pydantic models: `EmbedRequest`, `EmbedResult`, `EmbedResponse` | ~50 (lines 310-335) |

### 4. Documentation & RFCs

| File | Role |
|------|------|
| `docs/RFC_ocr_pipeline.md` | RFC: LightOnOCR pipeline design, rendering, model serving strategy, CLI API, error handling |
| `docs/RFC_entity_extraction_reliability.md` | RFC: Entity extraction reliability (GLiNER NER, not OCR-specific but related ingestion layer) |
| `output/extraction_data_summary.md` | Summary of Claude export extraction (ancillary, unrelated to OCR pipeline) |
| `output/extraction_validation_report.md` | Validation report for Claude export extraction (ancillary) |

### 5. Sample Data & Outputs

| File | Role | Size |
|------|------|------|
| `output/prezziario2025.PDF` | Full prezziario PDF (source) | ~12 MB |
| `output/shortprezziario2025.PDF` | Abbreviated prezziario PDF (source for testing) | ~1.1 MB |
| `corpus/shortprezziario2025_0f7d02.md` | Markdown output from Docling (alternate path) | ~1.5 MB |

### 6. Labor Tracking (OCR-related work sessions)

| File | Role |
|------|------|
| `labor-tracking/features_job_progress_20260510_160030.md` | Diagnosed CUDA 13 library mismatch on WSL2 for vLLM server |
| `labor-tracking/features_job_progress_20260510_182200.md` | Resolved C++ ABI/cuDNN/libnccl dependency cascade for vLLM |
| `labor-tracking/features_job_progress_20260510_214400.md` | (May contain OCR-related work) |
| `labor-tracking/features_job_progress_20260420_005344.md` | (May contain OCR-related work) |

### 7. Related External Resources

| File | Role |
|------|------|
| `$HOME/develops/WORKS/uwot-embed/ocr-reconciliation-stack-guide.md` | Agnostic OCR + invoice reconciliation architecture reference (the downstream product domain) |

---

## Data Flow Detail

### Step 1: PDF → OCR JSON (`ocr_document.py`)

**Rendering**: pypdfium2 at scale=2.77 (200 DPI / 72 DPI). A4 renders to ~1654×2338 px.

**Model**: `lightonai/LightOnOCR-2-1B-ocr-soup` served via vLLM (OpenAI-compatible `/v1/chat/completions`).

**System prompt**: Italian Construction Price List extractor prompt embedded in the RFC (see `docs/RFC_ocr_pipeline.md`).

**Output JSON**:
```json
{
  "source": "document.pdf",
  "model": "lightonai/LightOnOCR-2-1B-ocr-soup",
  "pages": [
    {"page": 1, "text": "# Markdown...\n\n| table | ...", "tokens_in": N, "tokens_out": M, "duration_ms": D}
  ]
}
```

**Two serving paths**:
1. **Primary** — vLLM server (CUDA GPU, batched). Start via `scripts/start_ocr_server.sh`.
2. **Fallback** — local Transformers inference (Apple Silicon, CPU). Unset `LIGHTONOCR_VLLM_URL`.

**Key env vars** (all overrideable):
- `LIGHTONOCR_VLLM_URL` (default: `http://localhost:8011/v1/chat/completions`)
- `LIGHTONOCR_MODEL_NAME` (default: `lightonai/LightOnOCR-2-1B-ocr-soup`)
- `LIGHTONOCR_TIMEOUT` (default: `120`), `LIGHTONOCR_MAX_RETRIES` (default: `3`)
- `LIGHTONOCR_MAX_TOKENS` (default: `4096`), `LIGHTONOCR_TEMPERATURE` (default: `0.2`)

### Step 2: OCR JSON → Clean Parquet (`prezziario_embed.py`)

**Pipeline steps**:
1. `parse_ocr_json()` — Parse HTML tables from each page via BeautifulSoup, extract `<td>` rows.
2. `merge_page_boundary_splits()` — Rejoin rows split across pages (two patterns: legacy CAL25_ and modern CAM26_).
3. `build_records()` — Extract tariff codes (`CAL25_...`, `CAM26_...`), clean descriptions, parse Italian-formatted prices (comma decimals), detect section headers.
4. `resolve_idem_references()` — Resolve "idem c.s." (same as above) references by finding the nearest preceding parent description and appending the differentiating suffix.
5. `embed_descriptions()` — Batch-embed via `EmbeddingModule` (Qwen3-Embedding-0.6B → 1024-dim vectors).
6. `save_parquet()` — Assemble DataFrame with columns: `tariff_code`, `nr`, `description`, `original_description`, `unit`, `price`, `is_section_header`, `text_vector`.

**Price parsing**: Handles Italian number words (compound forms like "duecentotrentaquattro/30838"), comma decimals, OCR typos.

### Step 3: Validate Parquet (`analyze_prezziario.py`)

**8 validation axes**:
1. **Structural integrity** — missing columns, null counts, row count, data types
2. **Tariff code validity** — CAL25 pattern match, empty codes, hierarchy depth
3. **Description quality** — OCR artifacts (unlikely letter sequences), "idem c.s." patterns, length distribution
4. **Unit consistency** — known units set (`m²`, `kg`, `cad`, etc.), empty units, non-standard forms map (`Tn`→`t`)
5. **Price sanity** — range check, outliers (IQR), zero/negative values
6. **Embedding quality** — NaN/Inf check, L2 normalization, near-duplicate vectors (threshold 0.9999)
7. **Semantic alignment** — cosine similarity between descriptions sharing a tariff prefix
8. **Data lineage** — cross-reference with embedding script processing steps

**CLI**: `uv run python scripts/analyze_prezziario.py [--json] [--dump-bad]`

### Step 4: Search (`memory/prezziari_search.py` + `api/v1/embed.py`)

- `PrezziariSearcher` loads a Parquet, builds FAISS `IndexFlatIP` on L2-normalized vectors.
- Lazy init with thread-safe double-checked locking.
- `search(query_text, top_k=3)` → returns `PrezziariMatch[]` with rank, tariff_code, description, unit, price, score.
- Module-level singleton via `get_prezziari_searcher()`.
- Configurable via `PREZZIARI_PARQUET_PATH` env var (default: `Prezzario-Articoli-2026_ocr.parquet`).
- REST API: `POST /embed` with `{"text": "...", "top_k": 5}` → `{"query": "...", "results": [...], "index_size": N}`.

### Step 5: Generic Document Embedding (`scripts/embed_document.py`)

Sibling script, not prezziari-specific:
- Takes any file (PDF, MD, DOCX, TXT) → chunks via section splitting → embeds via same Qwen3 model → stores in sqlite-vec.
- Bypasses the OCR/VLM path entirely for text-native documents.
- Uses Docling internally for PDF parsing (not VLM-based OCR).

---

## Model Serving Details

### vLLM Server (`scripts/start_ocr_server.sh`)

```bash
vllm serve lightonai/LightOnOCR-2-1B-ocr-soup \
    --host 0.0.0.0 --port 8011 \
    --gpu-memory-utilization 0.85 \
    --max-model-len 10000 \
    --dtype bfloat16                     # MANDATORY: fp16 produces garbage
    --limit-mm-per-prompt '{"image": 1}' \
    --mm-processor-cache-gb 0 \
    --no-enable-prefix-caching
```

**Constraints** (from community testing + model card):
- `--dtype bfloat16` is **mandatory** on CUDA. `fp16` produces "!!!!!" garbage output.
- `--limit-mm-per-prompt '{"image": 1}'` — one image per request.
- `--no-enable-prefix-caching` — required, or generation quality degrades.
- `--mm-processor-cache-gb 0` — avoids GPU memory fragmentation.

**Hardware**: RTX 4060 8GB is sufficient. Model is ~2-4 GB at bfloat16.

**Known issues** (WSL2):
- vLLM 0.20.2 links against CUDA 13 runtime (`libcudart.so.13`), but standard toolkits install CUDA 12.8. Needs `cuda-cudart-13-0`, `cuda-nvcc-13-0` packages from NVIDIA CUDA 13 apt repo.
- PyTorch 2.11.0 vs 2.10.0 C++ ABI mismatch triggered by vLLM dependency resolution. Full resolution requires `sudo apt install cuda-cudart-13-0`.

---

## Key Dependencies

| Dependency | Used By | Purpose |
|-----------|---------|---------|
| `pypdfium2` | `ocr_document.py`, `benchmark_pdf_to_image.py` | PDF → PNG rendering (already pulled by Docling) |
| `httpx` | `ocr_document.py` | HTTP client to vLLM (already in core deps) |
| `Pillow` | `ocr_document.py` | Image handling (already in tree) |
| `beautifulsoup4` | `prezziario_embed.py` | HTML table parsing from OCR output |
| `pandas` | `prezziario_embed.py`, `analyze_prezziario.py` | DataFrame + Parquet I/O |
| `numpy` | `prezziario_embed.py`, `analyze_prezziario.py`, `prezziari_search.py` | Vector operations |
| `sentence-transformers` | `memory/embedding.py` | Qwen3-Embedding-0.6B model |
| `faiss` | `memory/prezziari_search.py` | FAISS IndexFlatIP for cosine search |
| `vLLM` | `start_ocr_server.sh` | Model serving (external dependency) |
| `transformers` (git source) | `ocr_document.py` (fallback) | Local inference without vLLM |

---

## Testing & Validation

| Script | What It Tests | Command |
|--------|--------------|---------|
| `scripts/benchmark_pdf_to_image.py` | pypdfium2 vs pdf2image rendering throughput at concurrency levels 1-32+ | `python scripts/benchmark_pdf_to_image.py` |
| `scripts/analyze_prezziario.py` | 8-axis quality check on output Parquet | `python scripts/analyze_prezziario.py` |

**No dedicated unit tests** in `tests/` for the OCR pipeline scripts. They follow the standalone-script pattern (same as `embed_document.py`).

---

## Integration Points

| Integration | Description | Files |
|------------|-------------|-------|
| Orchestrator tool system | OCR is NOT wired as a tool. Future RFC could add a corpus tool that shells out to `ocr_document.py`. | `agents/tool_executor.py` (not yet) |
| Docling ingest path | Complementary: `ocr_document.py` produces Markdown; `ingest/ingest.py` can ingest it. | `ingest/ingest.py` |
| Embedding pipeline | OCR JSON `.text` fields can be fed to `embed_document.py` for chunking and vector storage. | `scripts/embed_document.py` |
| API server | `POST /embed` endpoint searches prezziari embeddings. | `api/v1/embed.py` |
| Tenant system | Scripts are tenant-agnostic. No tenant/org flags exist yet. | `tenants/` |
| Config system | Scripts read env vars (`LIGHTONOCR_*`), not `AgememConfig`. | `core/config.py` (not used) |
| FAISS search | Used by orchestrator memory agents for construction price lookups. | `memory/prezziari_search.py` |

---

## Known OCR Quirks (from `prezziario_embed.py` + `analyze_prezziario.py`)

1. **Price-row misalignment**: OCR sometimes shifts prices one row down (pages 3-4, e.g. Nr. 32 shows price of Nr. 31).
2. **Page-boundary splits**: Rows split across pages — two recovery patterns (CAL25_ legacy, CAM26_ modern).
3. **"idem c.s." references**: Items that inherit parent description with a suffix — resolved via common subsequence matching.
4. **Italian number words**: Compound forms ("duecentotrentaquattro/30838") parsed via greedy decomposition with OCR typo correction.
5. **Section headers detected by code depth**: Codes with ≤3 parts in the hierarchy are marked as `is_section_header`.
6. **Embedded prices in descriptions**: "euro (quattordici/30838)" extracted into `price_textual` field.
