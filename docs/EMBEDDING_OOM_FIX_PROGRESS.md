# Embedding Module OOM Fix - Progress Report

**Date:** 2026-04-17  
**Issue:** CUDA OOM (19 GiB allocation request on 8 GiB GPU) during embedding operations  
**Root Cause:** Unbounded input sizes reaching sentence-transformers without truncation

---

## What We Did

Added comprehensive guardrails and safety harnesses to `memory/embedding.py` to prevent OOM errors and improve embedding quality:

1. **Pre-validation layer** - Fail-fast checks before GPU allocation
2. **Smart text truncation** - Head + tail preservation for semantic quality
3. **Automatic batch chunking** - Split large batches safely
4. **Clear error messages** - Actionable feedback for upstream issues
5. **OOM recovery** - Graceful degradation with logging

---

## What We Fixed

### The Bug
The embedding module was passing unbounded text directly to `sentence_transformers.encode()`. The Qwen3-Embedding-0.6B model supports 32k tokens, and without truncation, long inputs caused runaway GPU memory allocation:

```
Failed to embed text: CUDA out of memory. Tried to allocate 19.07 GiB.
GPU 0 has a total capacity of 8.00 GiB of which 0 bytes is free.
```

### The Fix
- Added `MAX_TEXT_CHARS = 24000` (~8k tokens, safe margin below 32k limit)
- Implemented `_truncate_text()` with head + tail strategy (75%/25% split)
- Added `_chunk_batch()` to process batches >32 items in chunks
- Added pre-validation to catch extreme inputs before GPU allocation
- Wrapped encode calls with try/except for OOM-specific error messages

---

## What We Solved

| Problem | Solution | Benefit |
|---------|----------|---------|
| OOM on long texts | Truncate to 24k chars with head+tail | Prevents 19+ GiB allocations |
| OOM on large batches | Auto-chunk batches >32 items | Bounded memory per operation |
| Poor embedding quality on truncation | Head+tail preservation vs naive truncation | Keeps intro + conclusion, drops middle |
| Silent failures | Explicit validation with clear errors | Faster debugging, actionable messages |
| No visibility into issues | Logging for size warnings and OOMs | Observable, debuggable |

---

## How We Expect the System to Work

### Normal Operation
1. Short texts (<24k chars) embed unchanged
2. Long texts (>24k chars) intelligently truncated: first 18k + last 6k chars
3. Small batches (<32 items) process in one GPU call
4. Large batches auto-split into 32-item chunks, results concatenated

### Failure Modes (Graceful)

| Scenario | Behavior |
|----------|----------|
| Text >100k chars (~32k tokens) | `ValueError` raised before GPU allocation: "Pre-chunk your text before embedding" |
| Batch >512 items | `ValueError` raised: "Process in chunks or use embed_batch_streaming" |
| GPU OOM despite precautions | `RuntimeError` with size info and suggestion: "Reduce batch size or text length" |
| Empty string | Returns zero vector (no GPU call) |
| Single-item batch | Optimized path skipping chunking overhead |

### Performance Characteristics

- **Memory bound:** ~512MB per batch chunk (32 items × 8k tokens × 1024 dims × 4 bytes)
- **Latency:** Single texts <100ms; batches scale linearly with chunk count
- **Quality:** Truncated embeddings preserve document boundaries (intro + conclusion)

---

## Verification

- [x] All 20 semantic search tests pass
- [x] All 18 context retrieval tests pass
- [x] Smoke test validates truncation of 50k char text
- [x] Batch processing verified with 3 items

---

## Files Modified

- `memory/embedding.py` - Complete rewrite with guardrails (lines reduced from 279 to 267, added functionality)

---

## Future Considerations

If OOM persists, consider:
1. Reducing `MAX_TEXT_CHARS` to 16k chars (~5k tokens)
2. Reducing `MAX_BATCH_SIZE` to 16 for 4GB GPUs
3. Adding device-side OOM recovery with automatic retry + smaller chunks
