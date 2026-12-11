#!/usr/bin/env python3
"""
Embedding quality analyzer for document_embeddings.db.

Evaluates chunking strategy, embedding coherence, and retrieval readiness.
Produces a structured report with actionable recommendations.

Usage:
    python scripts/analyze_embeddings.py [--db document_embeddings.db] [--table doc] [--full]
"""

from __future__ import annotations

import argparse
import json
import math
import sqlite3
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

# ── Colour helpers ────────────────────────────────────────────────────────────

C_RED = "\033[91m"
C_GREEN = "\033[92m"
C_YELLOW = "\033[93m"
C_CYAN = "\033[96m"
C_BOLD = "\033[1m"
C_RESET = "\033[0m"


def red(s: str) -> str:
    return f"{C_RED}{s}{C_RESET}"


def green(s: str) -> str:
    return f"{C_GREEN}{s}{C_RESET}"


def yellow(s: str) -> str:
    return f"{C_YELLOW}{s}{C_RESET}"


def cyan(s: str) -> str:
    return f"{C_CYAN}{s}{C_RESET}"


def bold(s: str) -> str:
    return f"{C_BOLD}{s}{C_RESET}"


# ── Severity helpers ──────────────────────────────────────────────────────────


def severity(sim: float) -> str:
    """Color a similarity value by its retrieval usefulness."""
    if sim >= 0.80:
        return red(f"{sim:.4f}")  # Near-duplicate — bad
    if sim >= 0.60:
        return yellow(f"{sim:.4f}")  # High overlap — watch
    if sim >= 0.30:
        return green(f"{sim:.4f}")  # Healthy range
    return cyan(f"{sim:.4f}")  # Very distinct — could be too different


# ── Data loading ──────────────────────────────────────────────────────────────


def load_entries(conn: sqlite3.Connection, table_prefix: str) -> list[dict]:
    """Load all entries with their tags and embeddings."""
    table = f"{table_prefix}_entries"
    rows = conn.execute(
        f"SELECT entry_id, content, LENGTH(content), learning_score, tags, embedding "
        f"FROM {table} ORDER BY entry_id"
    ).fetchall()

    entries = []
    for row in rows:
        tags = json.loads(row[4]) if row[4] else []
        emb = np.frombuffer(row[5], dtype=np.float32) if row[5] else None
        entries.append({
            "entry_id": row[0],
            "content": row[1],
            "char_length": row[2],
            "learning_score": row[3],
            "doc_id": tags[0] if len(tags) > 0 else "?",
            "doc_title": tags[1] if len(tags) > 1 else "?",
            "section_path": tags[2] if len(tags) > 2 else "?",
            "chunk_tag": tags[3] if len(tags) > 3 else "chunk_?",
            "embedding": emb,
        })
    return entries


# ── Analysis functions ────────────────────────────────────────────────────────


def analyse_chunk_sizes(entries: list[dict]) -> dict:
    """Size distribution, tiny/oversized flags, variance."""
    sizes = [e["char_length"] for e in entries]
    est_tokens = [s / 4 for s in sizes]

    tiny = [(e["entry_id"][-12:], e["char_length"], e["section_path"])
            for e in entries if e["char_length"] < 200]
    very_large = [(e["entry_id"][-12:], e["char_length"], e["section_path"])
                  for e in entries if e["char_length"] > 3000]

    return {
        "count": len(sizes),
        "min": min(sizes),
        "max": max(sizes),
        "mean": statistics.mean(sizes),
        "median": statistics.median(sizes),
        "stdev": statistics.stdev(sizes) if len(sizes) > 1 else 0,
        "cv": statistics.stdev(sizes) / statistics.mean(sizes) if len(sizes) > 1 and statistics.mean(sizes) > 0 else 0,
        "p25": np.percentile(sizes, 25),
        "p75": np.percentile(sizes, 75),
        "p95": np.percentile(sizes, 95),
        "mean_tokens": statistics.mean(est_tokens),
        "median_tokens": statistics.median(est_tokens),
        "tiny_chunks": tiny,
        "very_large_chunks": very_large,
        "below_500": sum(1 for s in sizes if s < 500),
        "above_2000": sum(1 for s in sizes if s > 2000),
    }


def analyse_embeddings(entries: list[dict]) -> dict:
    """Embedding-level quality checks."""
    norms = []
    value_ranges = []
    means = []
    degens = 0
    dead_dims = defaultdict(int)  # dimension index -> count of near-zero values

    for e in entries:
        emb = e["embedding"]
        if emb is None:
            continue
        n = float(np.linalg.norm(emb))
        norms.append(n)
        value_ranges.append(float(emb.max() - emb.min()))
        means.append(float(emb.mean()))

        if n < 0.01:
            degens += 1

        for dim_idx in np.where(np.abs(emb) < 1e-6)[0]:
            dead_dims[int(dim_idx)] += 1

    dim = entries[0]["embedding"].shape[0] if entries else 0
    # Dimensions consistently dead across all entries
    consistently_dead = [d for d, cnt in dead_dims.items() if cnt == len(entries)]

    return {
        "dimension": dim,
        "count": len(norms),
        "degenerate_vectors": degens,
        "norm_mean": statistics.mean(norms) if norms else 0,
        "norm_std": statistics.stdev(norms) if len(norms) > 1 else 0,
        "value_range_mean": statistics.mean(value_ranges) if value_ranges else 0,
        "value_range_std": statistics.stdev(value_ranges) if len(value_ranges) > 1 else 0,
        "mean_of_means": statistics.mean(means) if means else 0,
        "consistently_dead_dims": consistently_dead,
        "dead_dim_count": len(consistently_dead),
    }


def analyse_similarity_matrix(entries: list[dict]) -> dict:
    """Pairwise cosine similarity analysis."""
    emb_arrays = [(e["entry_id"], e["embedding"]) for e in entries if e["embedding"] is not None]
    n = len(emb_arrays)
    similarities = []
    intra_section_sims = []
    inter_section_sims = []
    near_dupes = []  # >= 0.92 (system dedup threshold)

    # Use depth-2 section path for intra/inter grouping.
    # A single top-level heading (e.g. "## 7. ...") would make all pairs
    # intra-section, so we descend to sub-heading level when available.
    def _section_key(section_path: str) -> str:
        parts = [p.strip() for p in section_path.split(" > ") if p.strip()]
        # Use up to 2 levels deep for grouping
        return " > ".join(parts[:2]) if len(parts) >= 2 else (parts[0] if parts else "")

    for i in range(n):
        id_i, v_i = emb_arrays[i]
        sec_i = next((e["section_path"] for e in entries if e["entry_id"] == id_i), "")
        grp_i = _section_key(sec_i)
        for j in range(i + 1, n):
            id_j, v_j = emb_arrays[j]
            sec_j = next((e["section_path"] for e in entries if e["entry_id"] == id_j), "")
            grp_j = _section_key(sec_j)
            sim = float(np.dot(v_i, v_j))

            similarities.append(sim)

            if grp_i == grp_j:
                intra_section_sims.append(sim)
            else:
                inter_section_sims.append(sim)

            if sim >= 0.92:
                near_dupes.append((id_i[-12:], id_j[-12:], sim, sec_i, sec_j))

    all_sims = np.array(similarities)
    return {
        "pair_count": len(all_sims),
        "mean": float(all_sims.mean()) if len(all_sims) > 0 else 0,
        "median": float(np.median(all_sims)) if len(all_sims) > 0 else 0,
        "stdev": float(all_sims.std()) if len(all_sims) > 0 else 0,
        "min": float(all_sims.min()) if len(all_sims) > 0 else 0,
        "max": float(all_sims.max()) if len(all_sims) > 0 else 0,
        "p10": float(np.percentile(all_sims, 10)) if len(all_sims) > 0 else 0,
        "p90": float(np.percentile(all_sims, 90)) if len(all_sims) > 0 else 0,
        "below_0_2": int((all_sims < 0.2).sum()),
        "above_0_8": int((all_sims > 0.8).sum()),
        "intra_section_mean": statistics.mean(intra_section_sims) if intra_section_sims else 0,
        "inter_section_mean": statistics.mean(inter_section_sims) if inter_section_sims else 0,
        "separation_ratio": (statistics.mean(intra_section_sims) / statistics.mean(inter_section_sims))
        if inter_section_sims and statistics.mean(inter_section_sims) > 0 else 0,
        "near_duplicates": near_dupes,
    }


def analyse_section_coverage(entries: list[dict]) -> dict:
    """How evenly is the document covered by chunks?"""
    sections = defaultdict(list)
    for e in entries:
        sections[e["section_path"]].append(e["char_length"])

    sec_stats = {}
    for path, sizes in sections.items():
        sec_stats[path] = {
            "chunks": len(sizes),
            "total_chars": sum(sizes),
            "mean_chunk_size": statistics.mean(sizes),
        }

    # Sections with only 1 chunk and low char count = possibly under-split
    thin_sections = [
        (path, s["total_chars"])
        for path, s in sec_stats.items()
        if s["chunks"] == 1 and s["total_chars"] < 500
    ]

    return {
        "section_count": len(sections),
        "per_section": sec_stats,
        "all_single_chunk": all(s["chunks"] == 1 for s in sec_stats.values()),
        "thin_sections": thin_sections,
    }


def analyse_information_density(entries: list[dict]) -> dict:
    """Heuristic information density: content-to-heading ratio, stopword ratio."""
    import re

    scores = []
    heading_only = []

    for e in entries:
        content = e["content"]
        # Lines that are only markdown headings or separators
        heading_lines = sum(1 for line in content.split("\n")
                           if re.match(r"^(#{1,4}\s|\*\*\w|--|\|\s)", line.strip()))
        text_lines = sum(1 for line in content.split("\n")
                        if line.strip() and not re.match(r"^(#{1,4}\s|--|\|\s)", line.strip()))
        total_lines = max(1, heading_lines + text_lines)

        density = text_lines / total_lines

        # Chunks that are essentially just headings
        if text_lines == 0 and len(content) < 150:
            heading_only.append(e["entry_id"][-12:])

        scores.append(density)

    return {
        "mean_text_ratio": statistics.mean(scores) if scores else 0,
        "heading_only_chunks": heading_only,
        "low_density": [(e["entry_id"][-12:], e["char_length"])
                        for e, s in zip(entries, scores) if s < 0.3],
    }


# ── ASCII heatmap ─────────────────────────────────────────────────────────────


def ascii_heatmap(entries: list[dict], max_width: int = 80) -> str:
    """Render a compact ASCII similarity heatmap."""
    emb_data = [(e["entry_id"], e["embedding"], e["section_path"])
                for e in entries if e["embedding"] is not None]
    n = len(emb_data)
    if n == 0:
        return "(no embeddings)"

    labels = [eid[-12:] for eid, _, _ in emb_data]

    # Build similarity matrix
    sims = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i == j:
                sims[i][j] = 1.0
            elif i < j:
                s = float(np.dot(emb_data[i][1], emb_data[j][1]))
                sims[i][j] = s
                sims[j][i] = s

    shade_chars = " .:-=+*#@"
    lines = []
    lines.append("       " + "".join(f"{l:<7}" for l in labels[:max_width // 7]))

    for i in range(n):
        row = f"{labels[i]:<6} "
        for j in range(n):
            val = sims[i][j]
            idx = min(int(val * (len(shade_chars) - 1)), len(shade_chars) - 1)
            # Add colour for the lower triangle
            ch = shade_chars[idx]
            if i != j:
                ch = severity(val)[0]  # Use severity colour
                ch = shade_chars[idx]  # Use shade char
            row += ch * 6 + " "
        lines.append(row)

    # Legend
    lines.append("")
    lines.append("Scale: . (0.0)  : (0.15)  - (0.3)  = (0.45)  + (0.6)  * (0.75)  # (0.88)  @ (1.0)")
    return "\n".join(lines)


def section_adjacency_table(entries: list[dict]) -> str:
    """Show inter-chunk similarity grouped by section adjacency."""
    lines = []
    n = len(entries)
    for i in range(n):
        for j in range(i + 1, n):
            ei, ej = entries[i], entries[j]
            sim = float(np.dot(ei["embedding"], ej["embedding"]))
            adj = "adjacent" if j == i + 1 else f"gap={j - i - 1}"
            lines.append(
                f"  [{ei['entry_id'][-12:]} → {ej['entry_id'][-12:]}] "
                f"sim={severity(sim)}  ({adj})  "
                f"sec_i={ei['section_path'].split(' > ')[-1][:30]}"
            )
    return "\n".join(lines)


# ── Report rendering ──────────────────────────────────────────────────────────


def render_report(
    entries: list[dict],
    chunks: dict,
    embeddings: dict,
    similarity: dict,
    coverage: dict,
    density: dict,
    full: bool,
) -> str:
    """Produce the final text report."""
    lines = []

    def L(s=""):
        lines.append(s)

    L(bold("=" * 70))
    L(bold("  EMBEDDING QUALITY ANALYSIS REPORT"))
    L(bold("=" * 70))
    L()

    # ── 1. Overview ───────────────────────────────────────────────────────
    L(bold("1. DATABASE OVERVIEW"))
    L(f"   Total chunks:       {chunks['count']}")
    L(f"   Documents:          {len(set(e['doc_id'] for e in entries))}")
    docs = sorted(set((e["doc_id"], e["doc_title"]) for e in entries))
    for doc_id, doc_title in docs:
        doc_chunks = sum(1 for e in entries if e["doc_id"] == doc_id)
        L(f"     • {doc_title}  ({doc_id}) — {doc_chunks} chunks")
    L()

    # ── 2. Chunk size analysis ────────────────────────────────────────────
    L(bold("2. CHUNK SIZE DISTRIBUTION"))
    L(f"   Min:    {chunks['min']:6.0f} chars  (~{chunks['min']/4:.0f} tokens)")
    L(f"   Max:    {chunks['max']:6.0f} chars  (~{chunks['max']/4:.0f} tokens)")
    L(f"   Mean:   {chunks['mean']:6.0f} chars  (~{chunks['mean_tokens']:.0f} tokens)")
    L(f"   Median: {chunks['median']:6.0f} chars  (~{chunks['median_tokens']:.0f} tokens)")
    L(f"   StdDev: {chunks['stdev']:6.0f} chars  (CV: {chunks['cv']:.2f})")
    L(f"   P25:    {chunks['p25']:6.0f} chars")
    L(f"   P75:    {chunks['p75']:6.0f} chars")
    L(f"   P95:    {chunks['p95']:6.0f} chars")
    L()

    if chunks["tiny_chunks"]:
        L(yellow(f"   ⚠  {len(chunks['tiny_chunks'])} tiny chunk(s) (< 200 chars):"))
        for eid, sz, sec in chunks["tiny_chunks"]:
            L(yellow(f"      • {eid}: {sz} chars — {sec}"))
        L(yellow("      Tiny chunks encode mostly headings, not content. Retrieval"))
        L(yellow("      on these will match on topic words but carry no substance."))
        L()

    if chunks["very_large_chunks"]:
        L(yellow(f"   ⚠  {len(chunks['very_large_chunks'])} very large chunk(s) (> 3000 chars):"))
        for eid, sz, sec in chunks["very_large_chunks"]:
            L(yellow(f"      • {eid}: {sz} chars — {sec}"))
        L(yellow("      Large chunks produce 'blurred average' embeddings that hurt"))
        L(yellow("      retrieval precision for specific queries."))
        L()

    cv = chunks["cv"]
    if cv > 0.5:
        L(yellow(f"   ⚠  High size variance (CV={cv:.2f}). Uneven chunk sizes can cause"))
        L(yellow("      inconsistent retrieval behavior — some topics are under-represented"))
        L(yellow("      while others are over-represented in a single chunk."))
        L()

    if chunks["below_500"] > chunks["count"] * 0.3:
        L(red(f"   ✗  {chunks['below_500']}/{chunks['count']} chunks are under 500 chars."))
        L(red("      Chunking is not splitting sections. Consider reducing --chunk-size"))
        L(red("      or merging adjacent tiny sections before embedding."))
        L()

    # ── 3. Embedding quality ──────────────────────────────────────────────
    L(bold("3. EMBEDDING QUALITY"))
    L(f"   Dimension:           {embeddings['dimension']}")
    L(f"   Vector count:        {embeddings['count']}")
    L(f"   Degenerate vectors:  {embeddings['degenerate_vectors']}")
    L(f"   Norm (mean ± σ):     {embeddings['norm_mean']:.6f} ± {embeddings['norm_std']:.6f}")
    L(f"   Value range (mean):  {embeddings['value_range_mean']:.4f}")
    L(f"   Value range (σ):     {embeddings['value_range_std']:.4f}")
    L(f"   Centeredness:        {embeddings['mean_of_means']:.6f}  (ideal: ~0.0)")
    L(f"   Dead dimensions:     {embeddings['dead_dim_count']}/{embeddings['dimension']}")

    if embeddings["degenerate_vectors"] > 0:
        L(red(f"   ✗  {embeddings['degenerate_vectors']} degenerate (zero-norm) vectors!"))
    elif abs(embeddings["norm_mean"] - 1.0) > 0.001:
        L(yellow(f"   ⚠  Norms deviate from 1.0. Embeddings may not be L2-normalized."))
    else:
        L(green("   ✓  All vectors L2-normalized, no dead vectors."))

    if embeddings["dead_dim_count"] > 10:
        L(yellow(f"   ⚠  {embeddings['dead_dim_count']} dimensions consistently zero across"))
        L(yellow("      all chunks. Might indicate collapsed dimensions in the model."))
    L()

    # ── 4. Semantic coherence ─────────────────────────────────────────────
    L(bold("4. SEMANTIC COHERENCE (pairwise cosine similarity)"))
    L(f"   Pairs:              {similarity['pair_count']}")
    L(f"   Mean similarity:    {similarity['mean']:.4f}")
    L(f"   Median similarity:  {similarity['median']:.4f}")
    L(f"   StdDev:             {similarity['stdev']:.4f}")
    L(f"   Min / Max:          {similarity['min']:.4f} / {similarity['max']:.4f}")
    L(f"   P10 / P90:          {similarity['p10']:.4f} / {similarity['p90']:.4f}")
    L(f"   Pairs < 0.2:        {similarity['below_0_2']}  (very distinct)")
    L(f"   Pairs > 0.8:        {similarity['above_0_8']}  (near-duplicate)")
    L()

    # Intra vs inter section
    L(f"   Intra-section mean:  {similarity['intra_section_mean']:.4f}")
    L(f"   Inter-section mean:  {similarity['inter_section_mean']:.4f}")
    L(f"   Separation ratio:    {similarity['separation_ratio']:.2f}")

    sep = similarity["separation_ratio"]
    if sep > 2.0:
        L(green("   ✓  Strong section separation: chunks in the same section are"))
        L(green("      much more similar than across sections."))
    elif 1.0 < sep <= 2.0:
        L(yellow("   ⚠  Moderate section separation. The embedding model captures"))
        L(yellow("      document structure but sections are not sharply distinct."))
    elif sep <= 1.0 and similarity["pair_count"] > 1:
        L(red("   ✗  Intra-section similarity ≤ inter-section. The chunking"))
        L(red("      boundaries may not align with semantic boundaries."))
    L()

    # Near-duplicate check
    if similarity["near_duplicates"]:
        L(red(f"   ✗  {len(similarity['near_duplicates'])} near-duplicate pair(s) (cos_sim ≥ 0.92):"))
        for id1, id2, sim, sec1, sec2 in similarity["near_duplicates"]:
            L(red(f"      • {id1} ↔ {id2}: {sim:.4f}"))
            L(red(f"        {sec1}"))
            L(red(f"        {sec2}"))
        L(red("      These pairs cross the LTM dedup threshold — one would be dropped"))
        L(red("      in the Agemem pipeline."))
        L()

    # ── 5. Section coverage ───────────────────────────────────────────────
    L(bold("5. SECTION COVERAGE"))
    L(f"   Sections:           {coverage['section_count']}")
    L(f"   All single-chunk:   {coverage['all_single_chunk']}")

    if coverage["all_single_chunk"]:
        L(yellow("   ⚠  Every section fits in a single chunk. The document is either"))
        L(yellow("      too small for the configured --chunk-size, or it consists of"))
        L(yellow("      many very short sections. Consider merging related adjacent"))
        L(yellow("      sections into larger chunks for better semantic averaging."))
    L()

    # Section detail
    L("   Per-section breakdown:")
    for path, st in coverage["per_section"].items():
        flag = ""
        if st["total_chars"] < 200:
            flag = yellow(" [THIN]")
        L(f"     {path}")
        L(f"       chunks={st['chunks']}, total={st['total_chars']} chars, "
          f"mean={st['mean_chunk_size']:.0f} chars{flag}")
    L()

    # ── 6. Information density ────────────────────────────────────────────
    L(bold("6. INFORMATION DENSITY"))
    L(f"   Mean text ratio:    {density['mean_text_ratio']:.3f}  "
      f"(fraction of lines that carry content vs headings/formatting)")

    if density["heading_only_chunks"]:
        L(red(f"   ✗  {len(density['heading_only_chunks'])} heading-only chunk(s):"))
        for eid in density["heading_only_chunks"]:
            L(red(f"      • {eid} — this chunk is a heading with no body text"))
        L(red("      These produce embeddings of section titles only."))
        L(red("      Retrieval will match the topic but return no useful content."))
    elif density["mean_text_ratio"] > 0.5:
        L(green("   ✓  Chunks carry substantive content, not just headings."))
    L()

    # ── 7. Similarity matrix ──────────────────────────────────────────────
    L(bold("7. SIMILARITY MATRIX (cosine)"))
    L()
    L(ascii_heatmap(entries))
    L()

    if full:
        L(bold("8. SECTION-ADJACENCY DETAIL (full)"))
        L()
        L(section_adjacency_table(entries))
        L()

    # ── Summary & recommendations ─────────────────────────────────────────
    L(bold("=" * 70))
    L(bold("  SUMMARY & RECOMMENDATIONS"))
    L(bold("=" * 70))
    L()

    issues = []
    if chunks["tiny_chunks"]:
        issues.append(
            f"Tiny chunks: {len(chunks['tiny_chunks'])} chunks under 200 chars. "
            f"These encode headings with no body text. "
            f"→ Lower --chunk-size to force section splitting, or merge "
            f"adjacent tiny sections in the source document."
        )
    if coverage["all_single_chunk"]:
        issues.append(
            "No actual chunk splitting occurred — every section is a single chunk. "
            "The --chunk-size (default 4000) exceeds any section length. "
            "→ Either the document is too short (add more content) or "
            "--chunk-size should be reduced (e.g., 1000-1500) to force "
            "more granular chunks with overlap."
        )
    if similarity["above_0_8"] > 0:
        issues.append(
            f"Near-duplicate chunks: {similarity['above_0_8']} pairs above 0.8. "
            "→ Check if overlap is creating redundant chunks, or if content "
            "is genuinely repeated in the source."
        )
    if density["heading_only_chunks"]:
        issues.append(
            f"Heading-only chunks: {len(density['heading_only_chunks'])} chunks "
            "contain only markdown headings. They will match queries topically "
            "but return zero substantive content. → Filter these before "
            "embedding or merge with next section."
        )
    if chunks["below_500"] > chunks["count"] * 0.3:
        issues.append(
            f"Majority of chunks are small (< 500 chars). Small chunks give "
            f"sharp retrieval but poor context. → Increase overlap or merge "
            f"adjacent sections."
        )

    if not issues:
        L(green("No critical issues detected. The embedding quality looks good."))
    else:
        for i, issue in enumerate(issues, 1):
            L(f"{i}. {issue}")
            L()

    L("─" * 70)
    L("Metrics summary:")
    L(f"  chunks={chunks['count']}  "
      f"mean_size={chunks['mean']:.0f} chars  "
      f"size_cv={chunks['cv']:.2f}  "
      f"mean_sim={similarity['mean']:.4f}  "
      f"separation={similarity['separation_ratio']:.2f}  "
      f"dead_dims={embeddings['dead_dim_count']}  "
      f"heading_only={len(density['heading_only_chunks'])}")
    L()

    return "\n".join(lines)


# ── Main ──────────────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(
        description="Analyze embedding quality from document_embeddings.db",
    )
    parser.add_argument("--db", default="document_embeddings.db",
                        help="Path to the SQLite database")
    parser.add_argument("--table", default="doc",
                        help="Table prefix (default: doc)")
    parser.add_argument("--full", action="store_true",
                        help="Include full section-adjacency detail")
    parser.add_argument("--output", "-o", default=None,
                        help="Write report to file instead of stdout")
    args = parser.parse_args()

    db_path = Path(args.db)
    if not db_path.exists():
        print(f"[error] Database not found: {args.db}", file=sys.stderr)
        sys.exit(1)

    conn = sqlite3.connect(str(db_path))

    # Check table exists
    entries_table = f"{args.table}_entries"
    exists = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name=?",
        (entries_table,)
    ).fetchone()
    if not exists:
        print(f"[error] Table '{entries_table}' not found in {args.db}", file=sys.stderr)
        conn.close()
        sys.exit(1)

    entries = load_entries(conn, args.table)
    conn.close()

    if not entries:
        print("[error] No entries in database.", file=sys.stderr)
        sys.exit(1)

    if not any(e["embedding"] is not None for e in entries):
        print("[error] No embeddings found. Run embed_document.py first.", file=sys.stderr)
        sys.exit(1)

    chunks = analyse_chunk_sizes(entries)
    embs = analyse_embeddings(entries)
    sim = analyse_similarity_matrix(entries)
    cov = analyse_section_coverage(entries)
    dens = analyse_information_density(entries)

    report = render_report(entries, chunks, embs, sim, cov, dens, args.full)

    if args.output:
        Path(args.output).write_text(report)
        print(f"Report written to {args.output}")
    else:
        print(report)


if __name__ == "__main__":
    main()
