# RFC: Entity Extraction Reliability

**RFC ID**: RFC-entity-extraction-reliability
**Status**: Draft
**Author**: Claude Code
**Date**: 2026-05-10
**Target**: `ingest/ingest.py`, `tools/corpus.py`, `api/app.py`

---

## Abstract

Document ingestion via `POST /api/v1/documents/upload` silently produces documents with empty entities when the GLiNER NER model fails to initialize. The failure is swallowed at module load time, the document is written with `entities: {}`, the API returns 200 OK, and the agent cannot find the document via entity-based search. This RFC proposes replacing the fragile module-level init with a cached, retry-based loader, warming the model at API startup, and making the subprocess use the offline cache — so the model is always hot, loads sub-second, and the system fails fast if it cannot load.

---

## Problem Statement

### Symptom

Documents ingested via the API have `entities: {}` in their YAML frontmatter. The agent cannot find these documents through entity-based corpus search (`search_metadata`), and the automated context injection (`_search_corpus_for_context`) only searches body text via `grep_corpus`, never touching frontmatter.

Verified on 2026-05-10: `pa_esf12_26_1_discipl__di_gara_lavori_nuovo_edificio_selva_candida_signed_342f72.md` — ingested at 12:25, 202KB of markdown, `entities: {}`. Running entity extraction manually on the same file produces 22 populated buckets.

### The Fragile Init (`ingest/ingest.py:262-280`)

```python
try:
    from gliner import GLiNER
    _ner = GLiNER.from_pretrained(
        "urchade/gliner_medium-v2.1",
        max_length=384
    )
    NER_BACKEND = "gliner"
except ImportError:
    _ner = None
    NER_BACKEND = "none"
    print("[warn] gliner not installed — entity extraction disabled.")
except Exception as e:
    _ner = None
    NER_BACKEND = "none"
    print(f"[warn] GLiNER initialization failed: {e}")
```

Three failure modes:

1. **Runs at module import time** — no retry, no caller awareness, no error propagation.
2. **Broad `except Exception`** — catches everything (network timeouts, OOM, corrupt cache) and silently degrades.
3. **`GLiNER.from_pretrained()` hits HuggingFace on every cold load** — a network check on every subprocess spawn. A momentary DNS blip or rate limit produces an empty-entity document that can never self-heal.

### Why It's Intermittent

A document from the same user ingested 6 minutes earlier (`cmrc_2026_0086129_ssc_pfte_dg_18_doc_r00_signed_993a4a.md`) has populated entities. Another document from April 19 (`codice_appalti_dlgs_36_2023_...`) also has `entities: {}`. The pattern matches transient network/model-load failures — not a permanent misconfiguration.

### Subprocess Disposability

PDF ingestion spawns a fresh subprocess (`uv run ingest/ingest.py` — `tools/corpus.py:877`). Each subprocess re-imports the module, re-runs the init, re-checks HuggingFace, and discards the model on exit. There is no in-process cache across ingestions because there is no persistent process.

### Downstream Impact: Agent Cannot Find Documents

Even when entities ARE present, the orchestrator's automatic corpus context injection (`orchestrator.py:947`) only calls `grep_corpus()`, which strips YAML frontmatter (`tools/corpus.py:354`) and searches body text. Entities in frontmatter are only reachable via the `search_metadata` tool, which the LLM must explicitly invoke. Documents with empty entities are invisible to `search_metadata`.

---

## Assumptions

- **HuggingFace is reachable on first deploy.** The operator runs the initial `HF_HUB_OFFLINE=0` startup from an environment with outbound internet access. If this isn't true (air-gapped deploy), the operator must pre-seed `~/.cache/huggingface/` via a side channel.
- **~500MB disk footprint is acceptable.** `gliner_medium-v2.1` occupies roughly 500MB in the HuggingFace cache. This is a one-time cost shared across all processes on the same host.
- **Model cache is persistent across restarts.** The HuggingFace cache directory is not ephemeral (not a tmpfs, not cleaned by a cron job). If the operator runs a cache-cleaning policy, they must exclude the HuggingFace hub cache or re-warm it with `HF_HUB_OFFLINE=0` after cleaning.
- **Single model, single version.** We pin `urchade/gliner_medium-v2.1`. If we later need multiple models or version rotation, the loader signature will need to change — but that requirement doesn't exist today.

---

## Proposed Solution

Three changes, all targeting the ingestion layer. No new dependencies, no API surface changes.

### 1. Replace module-level init with a cached, retry-based loader

**File**: `ingest/ingest.py`

Remove the module-level try/except block. Replace with a `get_ner_model()` function that caches in-process, retries with backoff, and raises on terminal failure.

```python
_ner = None
NER_BACKEND = "none"
_MODEL_LOAD_LOCK = threading.Lock()
_MODEL_LOAD_RETRIES = 3

def get_ner_model(offline: bool = True):
    global _ner, NER_BACKEND

    if _ner is not None:
        return _ner

    with _MODEL_LOAD_LOCK:
        if _ner is not None:          # double-check under lock
            return _ner

        from gliner import GLiNER
        load_kwargs = {
            "max_length": 384,
            "local_files_only": offline,
        }

        if offline:
            # Offline path: fail fast. Retrying a missing cache file won't help.
            try:
                _ner = GLiNER.from_pretrained(
                    "urchade/gliner_medium-v2.1", **load_kwargs
                )
            except Exception as e:
                raise RuntimeError(
                    f"GLiNER initialization failed (offline mode): {e}\n"
                    f"  The model was not found in the local HuggingFace cache.\n"
                    f"  Run with HF_HUB_OFFLINE=0 once to download it."
                )
        else:
            # Online path: retry with backoff for transient network failures.
            for attempt in range(_MODEL_LOAD_RETRIES):
                try:
                    _ner = GLiNER.from_pretrained(
                        "urchade/gliner_medium-v2.1", **load_kwargs
                    )
                    break
                except Exception as e:
                    last_error = e
                    if attempt < _MODEL_LOAD_RETRIES - 1:
                        time.sleep(2 ** attempt)
            else:
                raise RuntimeError(
                    f"GLiNER initialization failed after {_MODEL_LOAD_RETRIES} "
                    f"attempts: {last_error}"
                )

        NER_BACKEND = "gliner"
        return _ner
```

Every call site that currently reads `NER_BACKEND` and `_ner` directly — the `extract_entities()` guard (line 538) and prediction calls (lines 553, 584), plus the print-format references in `ingest_markdown()` (line 955), `ingest_docx()` (line 1026), and `ingest()` (line 1138) — calls `get_ner_model()` instead. The function returns the cached model on all subsequent calls — sub-millisecond.

### 2. Warm up at API startup

**File**: `api/app.py`

Add a startup event handler that loads the model eagerly. If the model cannot load, the server refuses to start — no silent degradation.

```python
@app.on_event("startup")
async def warmup_ner_model():
    import os
    from ingest.ingest import get_ner_model
    offline = os.getenv("HF_HUB_OFFLINE", "0") == "1"
    get_ner_model(offline=offline)
```

### 3. Subprocess inherits offline mode

**File**: `tools/corpus.py` — `ingest_document_to_corpus()`

Pass `HF_HUB_OFFLINE=1` into the subprocess environment so the model is read from the HuggingFace cache on disk, skipping the network round-trip.

```python
elif suffix in (".pdf", ".docx"):
    cmd = [
        "uv", "run", "ingest/ingest.py",
        str(file_path),
        doc_type,
        "--labels", labels,
        "--corpus", str(target_corpus),
    ]
    if original_filename:
        cmd.extend(["--original-filename", original_filename])

    env = os.environ.copy()
    env["HF_HUB_OFFLINE"] = "1"

    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=600,
        cwd=str(Path(__file__).parent.parent),
        env=env,
    )
```

And in the subprocess entry point (or `get_ner_model`), `local_files_only=True` when `HF_HUB_OFFLINE=1`.

---

## Implementation Steps

| Step | File | Change |
|------|------|--------|
| 1 | `ingest/ingest.py` | Remove module-level GLiNER init (lines 262-280). Add `get_ner_model()` with lock, branched retry (offline=fail-fast, online=backoff), and `local_files_only` support. |
| 2 | `ingest/ingest.py` | Replace direct `_ner` / `NER_BACKEND` references: the `extract_entities()` guard (line 538) and prediction calls (lines 553, 584), and the print-format references in `ingest_markdown()` (line 955), `ingest_docx()` (line 1026), and `ingest()` (line 1138). All call `get_ner_model()` instead. |
| 3 | `api/app.py` | Add `@app.on_event("startup")` inside `create_app()` that calls `get_ner_model()`. Server fails fast if model unavailable. |
| 4 | `tools/corpus.py` | Pass `HF_HUB_OFFLINE=1` in subprocess `env` (line ~877). Subprocess inherits offline mode, reads from disk cache. |
| 5 | `ingest/ingest.py` | In `main()`, read `HF_HUB_OFFLINE` from env, pass to `get_ner_model()`. |
| 6 | `tests/test_entity_extraction.py` | Add `test_init_failure_fails_loud()` regression test (see Test Specification below). |

---

## Model Cache Lifecycle

```
First deployment (or model update):
  $ HF_HUB_OFFLINE=0 agemem-api
  → startup calls get_ner_model(offline=False)
  → GLiNER.from_pretrained() downloads ~500MB to ~/.cache/huggingface/
  → model loaded, server starts

Every subsequent start:
  $ agemem-api
  → startup calls get_ner_model(offline=True)
  → GLiNER.from_pretrained(local_files_only=True) reads from disk
  → sub-second load, server starts

Subprocess (PDF ingestion):
  → HF_HUB_OFFLINE=1 inherited
  → get_ner_model(offline=True) reads from same disk cache
  → no network, sub-second load

Model update:
  $ HF_HUB_OFFLINE=0 agemem-api
  → re-downloads if upstream changed
```

---

## Success Criteria

| Criterion | How Verified |
|-----------|-------------|
| API startup fails with clear error if model unavailable | Start server with no model cache and `HF_HUB_OFFLINE=0`, observe exit |
| Model loads sub-second when cached | Timed startup with warm cache |
| `extract_entities()` never silently returns `{}` due to init failure | Test with GLiNER import error mocked |
| Subprocess uses offline cache | Manual PDF upload, verify no HuggingFace requests in logs |
| Document ingested during transient network blip still gets entities | Kill network, upload PDF, verify entities populated |
| Existing test suite passes | `pytest tests/` |
| REPL unchanged | `uv run main.py`, run a conversation |

---

## Test Specification

### `tests/test_entity_extraction.py` — Regression test for fail-fast behavior

```python
import unittest
from unittest.mock import patch, MagicMock
import importlib

class TestEntityExtractionInit(unittest.TestCase):
    """Regression: GLiNER init failure must raise, never silently return {}."""

    def test_init_failure_fails_loud(self):
        """When GLiNER cannot load (offline mode, no cache), get_ner_model()
        raises RuntimeError — it does NOT leave NER_BACKEND="none" silently."""
        # Simulate a missing model in local cache
        with patch("gliner.GLiNER.from_pretrained") as mock_load:
            mock_load.side_effect = OSError("offline mode: file not found in cache")

            # Force-reload the ingest module so the module-level init doesn't
            # interfere (the test target is get_ner_model, not module init)
            import ingest.ingest
            importlib.reload(ingest.ingest)

            with self.assertRaises(RuntimeError) as ctx:
                ingest.ingest.get_ner_model(offline=True)

            self.assertIn("offline mode", str(ctx.exception))
            # Backend must not be set to "gliner" after a failed load
            self.assertEqual(ingest.ingest.NER_BACKEND, "none")
            self.assertIsNone(ingest.ingest._ner)

    def test_online_retries_then_raises(self):
        """Online path retries with backoff, then raises after exhausting attempts."""
        with patch("gliner.GLiNER.from_pretrained") as mock_load:
            mock_load.side_effect = ConnectionError("transient network failure")

            import ingest.ingest
            importlib.reload(ingest.ingest)

            with self.assertRaises(RuntimeError) as ctx:
                ingest.ingest.get_ner_model(offline=False)

            self.assertIn("3 attempts", str(ctx.exception))
            self.assertEqual(mock_load.call_count, 3)

    def test_cached_model_returns_immediately(self):
        """Second call returns the cached model without touching from_pretrained."""
        import ingest.ingest
        importlib.reload(ingest.ingest)

        # Seed the cache
        fake_model = MagicMock()
        ingest.ingest._ner = fake_model
        ingest.ingest.NER_BACKEND = "gliner"

        with patch("gliner.GLiNER.from_pretrained") as mock_load:
            result = ingest.ingest.get_ner_model()

        mock_load.assert_not_called()
        self.assertIs(result, fake_model)
```

The key assertion: `test_init_failure_fails_loud` locks in the behavior that a model-load failure produces a `RuntimeError`, not silent `entities: {}`. This is the regression test the current bug would have failed — before this RFC, the module-level `except Exception` would swallow the error and leave `NER_BACKEND="none"`.

---

## What We Do NOT Do

- **No async model loading** — the model is loaded once at startup, synchronously. Async adds complexity for no benefit here.
- **No lazy/on-demand fallback** — if the model can't load, the system refuses to start. Degraded mode (no entities) is worse than no service, because it produces silently-corrupt data.
- **No separate model server** — GLiNER runs in-process. A separate process would add deployment complexity and network latency to every extraction call.
- **No `search_metadata` in automated context injection** — that is a separate concern (RFC-async-api-concurrency covers corpus search improvements). This RFC fixes the data production side.

---

## Risks

| Risk | Mitigation |
|------|------------|
| ~500MB model download on first deploy | Acceptable; run once during deployment. Document in deploy docs. |
| HuggingFace cache eviction (disk full, manual cleanup) | Startup fails with clear error; operator re-downloads with `HF_HUB_OFFLINE=0`. |
| `threading.Lock()` import in `ingest/ingest.py` | Already a standard library import. No new dependency. |
| Double model load (API process + subprocess) | Both read from same disk cache. Subprocess model is freed on exit. Memory cost is per-process, not additive across requests. |

---

## References

- `ingest/ingest.py:262-280` — current module-level GLiNER init (fragile, catches all exceptions)
- `ingest/ingest.py:499-639` — `extract_entities()` — references `_ner` at lines 538, 553, 584
- `ingest/ingest.py:917-973` — `ingest_markdown()` — references `NER_BACKEND` at line 955
- `ingest/ingest.py:978-1066` — `ingest_docx()` — references `NER_BACKEND` at line 1026
- `ingest/ingest.py:1070-1179` — `ingest()` (PDF pipeline) — references `NER_BACKEND` at line 1138
- `tools/corpus.py:835-903` — `ingest_document_to_corpus()` (`.md` in-process and `.pdf` subprocess, no env passed at line 877)
- `tools/corpus.py:307-380` — `grep_corpus()` (strips frontmatter)
- `tools/corpus.py:262-305` — `search_metadata()` (searches frontmatter)
- `agents/orchestrator.py:947-1006` — `_search_corpus_for_context()` (uses `grep_corpus` only)
- `api/v1/documents.py:111-193` — `POST /documents/upload` endpoint
- `api/v1/retrieval.py:49-146` — `POST /retrieval/upload` endpoint
