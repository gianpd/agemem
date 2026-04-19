"""
scripts/embedding_memory_monitor.py
───────────────────────────────────
Monitor memory usage of the Qwen3-Embedding-0.6B model and print a summary.

Tracks:
  * Process RSS / Python heap before and after model load
  * GPU VRAM if CUDA is available
  * Per-call timing and memory delta for embed_text / embed_batch
  * sqlite-vec database size on disk
  * Vector index row count

Usage:
    python scripts/embedding_memory_monitor.py
    python scripts/embedding_memory_monitor.py --iterations 20
    python scripts/embedding_memory_monitor.py --batch-sizes 1 8 32
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import tracemalloc
from pathlib import Path

# ── Add project root to path so imports work from scripts/ ──
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def _bytes_to_mb(n: int) -> float:
    return n / (1024 * 1024)


def _get_process_rss() -> int:
    """Get current process RSS in bytes via /proc/self/status."""
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) * 1024  # kB -> bytes
    except Exception:
        pass
    try:
        import psutil
        return psutil.Process().memory_info().rss
    except Exception:
        return 0


def _get_gpu_stats() -> dict | None:
    """Return GPU memory stats if torch + CUDA are available."""
    try:
        import torch
        if not torch.cuda.is_available():
            return None
        idx = 0
        total = torch.cuda.get_device_properties(idx).total_mem
        allocated = torch.cuda.memory_allocated(idx)
        reserved = torch.cuda.memory_reserved(idx)
        return {
            "device": torch.cuda.get_device_name(idx),
            "total_vram_mb": _bytes_to_mb(total),
            "allocated_mb": _bytes_to_mb(allocated),
            "reserved_mb": _bytes_to_mb(reserved),
            "free_mb": _bytes_to_mb(total - reserved),
        }
    except Exception:
        return None


def _find_semantic_db() -> Path | None:
    """Locate the ltm_semantic.db file."""
    candidates = [
        PROJECT_ROOT / "agent_memory" / "ltm_semantic.db",
        PROJECT_ROOT / "ltm_semantic.db",
    ]
    for p in candidates:
        if p.exists():
            return p
    return None


def _count_vectors(db_path: Path) -> int:
    """Count rows in the vector index table."""
    import sqlite3
    import sqlite_vec

    db = sqlite3.connect(str(db_path))
    db.enable_load_extension(True)
    sqlite_vec.load(db)
    try:
        row = db.execute("SELECT COUNT(*) FROM ltm_vec_index").fetchone()
        return row[0] if row else 0
    except Exception:
        return 0
    finally:
        db.close()


def _section(title: str) -> None:
    width = 56
    print(f"\n{'─' * width}")
    print(f"  {title}")
    print(f"{'─' * width}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Monitor embedding model memory usage")
    parser.add_argument("--iterations", type=int, default=10, help="Single-embed iterations")
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 8, 32],
                        help="Batch sizes to benchmark")
    args = parser.parse_args()

    # ── 1. Baseline memory ──────────────────────────────────────
    tracemalloc.start()
    rss_before = _get_process_rss()
    snapshot_before = tracemalloc.take_snapshot()

    _section("BASELINE (before model load)")
    print(f"  Process RSS:  {_bytes_to_mb(rss_before):.1f} MB")

    gpu_before = _get_gpu_stats()
    if gpu_before:
        print(f"  GPU:          {gpu_before['device']}")
        print(f"  VRAM total:   {gpu_before['total_vram_mb']:.0f} MB")
        print(f"  VRAM used:    {gpu_before['allocated_mb']:.1f} MB")
    else:
        print("  GPU:          not available (CPU mode)")

    # ── 2. Load model ───────────────────────────────────────────
    _section("LOADING MODEL")
    from memory.embedding import EmbeddingModule

    t0 = time.perf_counter()
    module = EmbeddingModule()
    _ = module.model  # trigger lazy load
    load_time = time.perf_counter() - t0

    rss_after_load = _get_process_rss()
    snapshot_after_load = tracemalloc.take_snapshot()
    load_delta_rss = rss_after_load - rss_before

    print(f"  Model:        {module.MODEL_NAME}")
    print(f"  Dimensions:   {module.EMBEDDING_DIM}")
    print(f"  Load time:    {load_time:.2f}s")
    print(f"  RSS delta:    {_bytes_to_mb(load_delta_rss):.1f} MB  (now {_bytes_to_mb(rss_after_load):.1f} MB)")

    # tracemalloc diff
    top_stats = snapshot_after_load.compare_to(snapshot_before, "lineno")[:5]
    print(f"  Top heap allocs during load:")
    for stat in top_stats:
        print(f"    {stat}")

    gpu_after = _get_gpu_stats()
    if gpu_after:
        print(f"  VRAM delta:   {gpu_after['allocated_mb'] - (gpu_before['allocated_mb'] if gpu_before else 0):.1f} MB")
        print(f"  VRAM used:    {gpu_after['allocated_mb']:.1f} / {gpu_after['total_vram_mb']:.0f} MB")

    # ── 3. Single-embed benchmark ───────────────────────────────
    _section(f"SINGLE EMBED  (x{args.iterations})")
    sample_text = "The quick brown fox jumps over the lazy dog. " * 10

    rss_before_embed = _get_process_rss()
    times: list[float] = []
    for i in range(args.iterations):
        t0 = time.perf_counter()
        emb = module.embed_text(sample_text)
        times.append(time.perf_counter() - t0)

    rss_after_embed = _get_process_rss()
    rss_drift = rss_after_embed - rss_before_embed

    print(f"  Input length: {len(sample_text)} chars")
    print(f"  Output shape: {emb.shape}")
    print(f"  Avg latency:  {sum(times)/len(times)*1000:.1f} ms")
    print(f"  Min / Max:    {min(times)*1000:.1f} / {max(times)*1000:.1f} ms")
    print(f"  RSS drift:    {_bytes_to_mb(rss_drift):+.2f} MB across {args.iterations} calls")

    # ── 4. Batch benchmark ──────────────────────────────────────
    _section("BATCH EMBED")
    for bsize in args.batch_sizes:
        texts = [sample_text] * bsize
        rss_pre = _get_process_rss()
        t0 = time.perf_counter()
        batch = module.embed_batch(texts)
        elapsed = time.perf_counter() - t0
        rss_post = _get_process_rss()

        per_item_ms = elapsed / bsize * 1000
        print(f"  batch={bsize:>3d}  shape={str(batch.shape):>14s}  "
              f"wall={elapsed*1000:>7.1f}ms  per_item={per_item_ms:>6.1f}ms  "
              f"rss_delta={_bytes_to_mb(rss_post - rss_pre):+.2f}MB")

    # ── 5. Long-text / truncation benchmark ─────────────────────
    _section("LONG TEXT  (truncation guardrail)")
    long_text = "word " * 20_000  # 100k chars
    rss_pre = _get_process_rss()
    t0 = time.perf_counter()
    try:
        long_emb = module.embed_text(long_text)
        elapsed = time.perf_counter() - t0
        rss_post = _get_process_rss()
        print(f"  Input:        {len(long_text):,} chars  (truncated)")
        print(f"  Output shape: {long_emb.shape}")
        print(f"  Latency:      {elapsed*1000:.1f} ms")
        print(f"  RSS delta:    {_bytes_to_mb(rss_post - rss_pre):+.2f} MB")
    except ValueError as e:
        elapsed = time.perf_counter() - t0
        rss_post = _get_process_rss()
        print(f"  Input:        {len(long_text):,} chars")
        print(f"  Guardrail:    OK — ValueError raised as expected")
        print(f"  Message:      {e}")
        print(f"  Wall time:    {elapsed*1000:.1f} ms")
        print(f"  RSS delta:    {_bytes_to_mb(rss_post - rss_pre):+.2f} MB")

    # ── 6. Vector database stats ────────────────────────────────
    _section("VECTOR DATABASE")
    db_path = _find_semantic_db()
    if db_path:
        db_size = db_path.stat().st_size
        vec_count = _count_vectors(db_path)
        est_vec_bytes = vec_count * 1024 * 4  # 1024 floats * 4 bytes
        print(f"  Path:         {db_path}")
        print(f"  File size:    {_bytes_to_mb(db_size):.1f} MB")
        print(f"  Vectors:      {vec_count:,}")
        print(f"  Est. vector data: {_bytes_to_mb(est_vec_bytes):.1f} MB")
        overhead = db_size - est_vec_bytes
        print(f"  SQLite overhead:  {_bytes_to_mb(overhead):.1f} MB")
    else:
        print("  No ltm_semantic.db found. Run the agent first to create it.")

    # ── 7. Final summary ────────────────────────────────────────
    _section("SUMMARY")
    rss_final = _get_process_rss()
    gpu_final = _get_gpu_stats()
    print(f"  Model load cost:   {_bytes_to_mb(load_delta_rss):+.1f} MB RSS")
    print(f"  Total RSS now:     {_bytes_to_mb(rss_final):.1f} MB")
    if gpu_final:
        pct = gpu_final['allocated_mb'] / gpu_final['total_vram_mb'] * 100
        print(f"  GPU VRAM used:     {gpu_final['allocated_mb']:.1f} / {gpu_final['total_vram_mb']:.0f} MB ({pct:.1f}%)")
    print(f"  Single embed avg:  {sum(times)/len(times)*1000:.1f} ms")
    if db_path:
        print(f"  Stored vectors:    {vec_count:,}")
    print()


if __name__ == "__main__":
    main()
