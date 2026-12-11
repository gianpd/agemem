# Agemem Server RAM Optimization Report

**Baseline commit:** `867b6708` (pristine tree) · **After:** same commit + surgical changes listed in §3
**Probe:** `scripts/server_ram_probe.py` (stdlib + psutil, offline, deterministic — one command per label)
**Raw artifacts:** `ram_optimization_data/baseline.json`, `after.json`, `profile_baseline.json`, `profile_after.json`, `server_{baseline,after}.log`

---

## 1. Profiling findings (C2 — every number from a probe run)

### 1.1 Baseline steady-state server RAM (serve probe, pristine tree)

| Process | Role | Median RSS |
|---|---|---|
| `python3 -m api.app` | API server (holds embed stack) | 3532.98 MB |
| `uv run python3 -m api.app` | uv wrapper | 38.68 MB |
| **Total (C3 metric)** | | **3571.66 MB** |

Idle RSS (server up, `/embed` never called — first warm-up sample): **105.27 MB**
baseline / 105.01 MB after — the heavy stack is fully lazy in both runs; the
3571.66 → 2055.70 MB difference is entirely the loaded `/embed` stack.

57 steady samples at 1 s cadence over a 60 s window after warm-up; min = median = peak
(RSS flat once lazy loads complete). Warm-up: first `/embed` 200 after 5.2 s
(torch + model + FAISS + parquet become resident on first request).

### 1.2 Ranked subsystem RAM (profile probe — fresh subprocess per measurement, baseline interpreter 13.75 MB)

| Rank | Subsystem | Baseline RSS delta | After RSS delta | Evidence |
|---|---|---|---|---|
| 1 | Embedding stack: torch + sentence-transformers + Qwen3-Embedding-0.6B + 1 encode | **+2801.83 MB** | **+1491.68 MB** | `profile_*.json:embedding_stack_load` |
| 2 | FAISS/parquet stack (old recipe: `pd.read_parquet` + `.tolist()` + IndexFlatIP; profile replays the original recipe in both labels as reference) | **+831.19 MB** | +836.05 MB (same old recipe) | `profile_*.json:faiss_parquet_load`; new path measured separately: **+598.9 MB** (§3.1) |
| 3 | uv wrapper process (separate PID, counted in total) | 38.68 MB | 38.21 MB | serve probe per-pid medians |
| 4 | `import api.app` eager cost (numpy + fastapi only — heavy deps already lazy) | +48.40 MB | +48.56 MB | `profile_*.json:api_app_import` |

Heavy-module eager-import costs, measured individually in fresh processes (torch +492.3,
sentence_transformers +787.1, transformers +549.3, gliner +801.6, pandas +88.8,
pyarrow +41.8, faiss +28.5, fastapi +26.6 MB — `profile_baseline.json:import_costs`).
A `sys.modules` snapshot after `import api.app` shows only **numpy** and **fastapi** of the
heavy set are eagerly loaded; docling/gliner/PIL show +0.0 MB (namespace-only). So there is
**no eager-import redundancy at the API layer to remove** — measured, not assumed.

### 1.3 Root causes (measured decompositions)

**(a) fp32→GPU staging leaves ~1.15 GB of freed-but-unreturned glibc heap.**
Fresh-process model load onto `cuda:0`: RSS after one encode = 2823 MB
(anon 2321 / file 424). One `gc.collect()` + `libc.malloc_trim(0)` → **1671 MB,
stable across subsequent encodes**. The checkpoint ships fp32 (595.8M params × 4 B ≈ 2.4 GB);
the CPU-side staging is logically freed after the GPU copy but glibc keeps the pages.
`low_cpu_mem_usage=True` measured: **no effect** (2723 MB after load, same as default).

**(b) Whole-column `text_vector` read leaves ~715 MB residue for 165 MB of data.**
Per-column measurement (`pq.read_table(columns=[c])`, fresh process): `text_vector` alone
→ +715 MB RSS for 165 MB of arrow values (heavily compressed on disk; decompression
staging stays resident). All five metadata columns together → ~+20 MB. The FAISS
IndexFlatIP itself is 20814 × 1024 × 4 B = **85 MB** — the only large structure that must
stay live, plus a slim metadata table.

**(c) fp16 load measured:** `torch_dtype=float16` → 2195 MB after encode (−628 MB vs fp32)
but changes embedding floats (0.06569629 → 0.0658). Rejected — see §2.2.

---

## 2. Strategy evaluation (C4)

### 2.1 Option (a): split the /embed stack into a separate service — **REJECTED**

Measured evidence: the embed stack is ~3.4 GB of *resident* memory in whichever process
hosts it (§1.2 rank 1+2). A separate embed service shrinks the API process to ~62 MB but
the **total RSS of the agemem service processes — the C3 metric and the real machine
footprint — stays ~3.5 GB**, because `/embed` must stay available, so the embed service
must stay resident too. Splitting moves RAM between processes; it removes none of the
measured waste (§1.3 a/b). It also adds IPC + lifecycle complexity for zero total gain.
**Decision: rejected.**

### 2.2 Option (b): redundancy / incongruence removal — **CHOSEN**

| Change | Removes | Measured saving | Numeric risk |
|---|---|---|---|
| b1. Batched `text_vector` read (4096-row batches), slim metadata columns (`nr`, `original_description` never materialized) | ~715 MB decompression residue + unused columns + duplicate vector copies | −831→−599 MB fresh-process (−232 MB); −198 MB net in-server after shared-import overlap | None — identical bytes into identical IndexFlatIP |
| b2. `gc.collect()` + `malloc_trim(0)` after first model load | ~1.15 GB unreturned glibc heap from fp32→GPU staging | −1318 MB (embedding stack 2801.83→1491.68, fresh-process) | None — releases already-freed memory |

Rejected sub-option: **fp16 model load** (−628 MB) — alters embedding numerics for every
`EmbeddingModule` consumer (LTM semantic search, prezziari queries) while the zero-risk
changes already exceed the target by ~3×.

---

## 3. Implemented change (surgical, 2 files)

### 3.1 `memory/prezziari_search.py` — `PrezziariSearcher._ensure_built()`

* `text_vector` now read via `pyarrow.ParquetFile.iter_batches(batch_size=4096)` and
  converted per batch to a contiguous float32 array (no Python-list materialization,
  no whole-column decompression). Measured fresh-process cost of the new build:
  **+598.9 MB transient peak → steady live set = 85 MB index + slim df** (old: +831 MB).
* Metadata table reads only `tariff_code, description, unit, price, is_section_header`
  (columns absent from a parquet are skipped — matches previous `.get()` defaults).
* Row order and index contents are unchanged (same order of rows, same float32 values,
  same `faiss.normalize_L2`, same `IndexFlatIP`).

### 3.2 `memory/embedding.py` — `_trim_process_heap()` after first model load

* New module-level helper: `gc.collect()` + `ctypes.CDLL("libc.so.6").malloc_trim(0)`,
  wrapped in try/except (no-op on non-glibc platforms; never blocks model loading).
* Called once in the lazy `model` property right after `SentenceTransformer(...)`
  succeeds. Measured effect: embedding-stack process RSS 2801.83 → 1491.68 MB.

No other files touched. No config values added or changed.

---

## 4. Before/after proof (C3)

Identical procedure, same commit, same probe script, same workload, 60 s steady window:

| Metric | Baseline | After | Ratio |
|---|---|---|---|
| **Steady-state TOTAL RSS (median)** | **3571.66 MB** | **2055.70 MB** | **0.5756** |
| Steady-state TOTAL RSS (peak) | 3571.66 MB | 2055.70 MB | 0.5756 |
| API python process (median) | 3532.98 MB | 2017.49 MB | 0.5711 |
| uv wrapper (median) | 38.68 MB | 38.21 MB | — |
| Warm-up time to first /embed 200 | 5.2 s | 5.4 s | — |

**Result: 42.4% reduction (ratio 0.5756 ≤ 0.85 required). PASS.**

## 5. Equivalence proof (C5)

1. `.venv/bin/python -m unittest tests.test_agemem -v` → **40 tests OK** (2 skipped, pre-existing skips) — exit 0.
2. `.venv/bin/python -m pytest tests/test_prezziari_search.py tests/test_api_documents.py -q` → **34 passed** — exit 0.
3. Deterministic probe responses, baseline vs after:
   * All 12 steady-state rounds × 3 probes (health, documents_list, embed): **byte-identical
     bodies (sha256) and identical status codes** (200/401/200 in both runs — documents_list
     401 is the pre-existing deterministic auth behavior).
   * Final `/embed` response: same query, same `index_size` (20814), and all 3 results
     identical field-by-field **including float `score` and `score_pct` to the last digit**
     (e.g. rank 1 `CAM26_MT.A.07.024`) — numeric tolerance was not even needed.
4. No feature disabled; all tests offline (no LLM, no network beyond localhost).

## 6. Behavior/config changes list

| Change | Behavioral effect | Justification |
|---|---|---|
| Batched parquet vector read + slim metadata columns in `PrezziariSearcher` | None observable via API (responses byte-identical; `nr`/`original_description` were never returned by any endpoint or used by `search()`) | Removes ~715 MB decompression residue + unused columns |
| One-shot `gc + malloc_trim` after first model load in `EmbeddingModule` | None — releases already-freed heap; embeddings bit-identical (§5.3) | Returns ~1.3 GB to the OS |
| No dtype change (fp32 kept), no service split, no config/threshold changes | — | fp16 rejected (numeric drift); split rejected (§2.1) |

**Unchosen strategy documented:** service split — rejected with measured reason (§2.1).
