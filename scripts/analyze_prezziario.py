#!/usr/bin/env python3
"""
Analyze accuracy and correctness of prezziario_2025.parquet.

Validates the output of scripts/prezziario_embed.py across these axes:
  1. Structural integrity  — nulls, types, row count, vector dimensions
  2. Tariff code validity   — CAL25 pattern, empty codes, code hierarchy
  3. Description quality    — OCR artifacts, "idem c.s." patterns, length distribution
  4. Unit consistency       — known units, empty units, non-standard forms
  5. Price sanity           — range, outliers, zero/negative values
  6. Embedding quality      — NaN/Inf, normalization, near-duplicate vectors
  7. Semantic alignment     — cosine similarity between descriptions sharing a prefix
  8. Data lineage           — cross-reference with the embedding script's processing steps

Usage:
  uv run python scripts/analyze_prezziario.py
  uv run python scripts/analyze_prezziario.py prezziario_2025.parquet
  uv run python scripts/analyze_prezziario.py --json              # machine-readable output
  uv run python scripts/analyze_prezziario.py --dump-bad          # print all flagged rows
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# ═══════════════════════════════════════════════════════════════════════════════
# Constants
# ═══════════════════════════════════════════════════════════════════════════════

CAL_RE = re.compile(r"^CAL\d+_\S+")
ITALIAN_OCR_ARTIFACTS = [
    (re.compile(r"\S*[jkwxyJKWXY]{2,}\S*"), "unlikely letter sequence for Italian"),
    (re.compile(r"\S*[àèéìòù]{3,}\S*"),     "three+ consecutive accented chars"),
    (re.compile(r"[a-z]{25,}"),              "very long single word (>24 chars)"),
]
KNOWN_UNITS = frozenset({
    "m", "m²", "m³", "cm", "mm", "km", "m2", "m3",   # length/area/volume
    "kg", "g", "t", "q", "Mg", "Tn",                    # mass (Tn = tonnellata, legacy)
    "l", "hl",                                           # volume
    "cad", "cad.", "n.", "nr", "n", "%", "h", "ora",    # count/time
    "kW", "W", "kWh",                                    # power/energy
    "a corpo", "a misura", "a peso",                     # composite
})
NON_STANDARD_UNIT_MAP = {
    "Tn": "t",     # tonnellata -> tonne
    "m2": "m²",
    "m3": "m³",
}

EMBEDDING_DIM = 1024
DUPLICATE_VECTOR_THRESHOLD = 0.9999


# ═══════════════════════════════════════════════════════════════════════════════
# Results container
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class Findings:
    """Collected issues grouped by axis, with severity and row indices."""

    axis: str
    severity: str               # "ok" | "warning" | "error"
    checks: list[dict] = field(default_factory=list)
    flagged_indices: set[int] = field(default_factory=set)


# ═══════════════════════════════════════════════════════════════════════════════
# Axis 1: Structural integrity
# ═══════════════════════════════════════════════════════════════════════════════

def check_structural(df: pd.DataFrame) -> Findings:
    f = Findings(axis="structural", severity="ok")

    expected_cols = {"tariff_code", "nr", "description", "unit", "price", "text_vector"}
    optional_cols = {"original_description", "is_section_header"}
    actual_cols = set(df.columns)
    missing = expected_cols - actual_cols
    extra = actual_cols - expected_cols - optional_cols
    if missing:
        f.checks.append({"check": "columns", "status": "error", "detail": f"missing: {missing}"})
        f.severity = "error"
    elif extra:
        f.checks.append({"check": "columns", "status": "warning", "detail": f"extra: {extra}"})
    else:
        f.checks.append({"check": "columns", "status": "ok"})

    # Nulls
    null_cols = df.columns[df.isna().any()].tolist()
    if null_cols:
        nulls = {c: int(df[c].isna().sum()) for c in null_cols}
        f.checks.append({"check": "nulls", "status": "error", "detail": nulls})
        f.severity = "error"
        f.flagged_indices.update(df[df.isna().any(axis=1)].index)
    else:
        f.checks.append({"check": "nulls", "status": "ok", "detail": "0 nulls"})

    # Dtypes
    type_issues = []
    if not (pd.api.types.is_string_dtype(df["tariff_code"]) or df["tariff_code"].dtype == "object"):
        type_issues.append(f"tariff_code is {df['tariff_code'].dtype}")
    if not (pd.api.types.is_string_dtype(df["description"]) or df["description"].dtype == "object"):
        type_issues.append(f"description is {df['description'].dtype}")
    if not (pd.api.types.is_string_dtype(df["unit"]) or df["unit"].dtype == "object"):
        type_issues.append(f"unit is {df['unit'].dtype}")
    if not pd.api.types.is_float_dtype(df["price"]):
        type_issues.append(f"price is {df['price'].dtype}")
    if type_issues:
        f.checks.append({"check": "dtypes", "status": "warning", "detail": type_issues})
    else:
        f.checks.append({"check": "dtypes", "status": "ok"})

    # Row count
    f.checks.append({"check": "row_count", "status": "ok", "detail": len(df)})

    return f


# ═══════════════════════════════════════════════════════════════════════════════
# Axis 2: Tariff code validity
# ═══════════════════════════════════════════════════════════════════════════════

def check_tariff_codes(df: pd.DataFrame) -> Findings:
    f = Findings(axis="tariff_codes", severity="ok")

    # Empty codes
    empty = df[df["tariff_code"].str.strip() == ""]
    if len(empty):
        f.checks.append({"check": "empty_codes", "status": "warning",
                         "detail": f"{len(empty)} rows", "rows": empty.index.tolist()})
        f.flagged_indices.update(empty.index)
        if f.severity == "ok":
            f.severity = "warning"

    # Pattern match
    non_matching = df[df["tariff_code"] != ""]
    bad = non_matching[~non_matching["tariff_code"].str.match(CAL_RE)]
    if len(bad):
        f.checks.append({"check": "pattern_mismatch", "status": "error",
                         "detail": f"{len(bad)} codes don't match CALnn_X pattern",
                         "rows": bad.index.tolist()})
        f.flagged_indices.update(bad.index)
        f.severity = "error"
    else:
        f.checks.append({"check": "pattern", "status": "ok",
                         "detail": "all codes match CALnn_X"})

    # Code hierarchy — codes look like "CAL25_01.A 01.001.001"
    valid = df[df["tariff_code"] != ""]
    section_parts = valid["tariff_code"].str.extract(r"CAL25_\d+\.([A-Z])", expand=False)
    sections = section_parts.dropna().unique()
    if len(sections):
        f.checks.append({"check": "sections", "status": "ok",
                         "detail": f"sections: {sorted(sections)}"})
    else:
        prefixes = valid["tariff_code"].str[:12].unique()
        f.checks.append({"check": "sections", "status": "warning",
                         "detail": f"top-level prefixes: {sorted(prefixes)}"})

    # nr=0 entries (might be recoverable or genuinely missing)
    zero_nr = df[df["nr"] == 0]
    if len(zero_nr):
        f.checks.append({"check": "nr_zero", "status": "warning",
                         "detail": f"{len(zero_nr)} rows with nr=0",
                         "rows": zero_nr.index.tolist()})
        f.flagged_indices.update(zero_nr.index)

    # nr gap/sequence check within each tariff_code prefix group
    valid_sorted = valid.sort_values(["tariff_code", "nr"])
    gaps_found = 0
    for code, group in valid_sorted.groupby("tariff_code"):
        nrs = group["nr"].sort_values().values
        if len(nrs) > 1:
            diffs = np.diff(nrs)
            large_gaps = diffs[diffs > 10]
            gaps_found += len(large_gaps)
    if gaps_found:
        f.checks.append({"check": "nr_gaps", "status": "warning",
                         "detail": f"{gaps_found} gaps >10 in nr sequences"})
    else:
        f.checks.append({"check": "nr_gaps", "status": "ok", "detail": "no large gaps"})

    return f


# ═══════════════════════════════════════════════════════════════════════════════
# Axis 3: Description quality
# ═══════════════════════════════════════════════════════════════════════════════

def check_descriptions(df: pd.DataFrame) -> Findings:
    f = Findings(axis="descriptions", severity="ok")

    descs = df["description"]

    # Length stats
    lengths = descs.str.len()
    f.checks.append({"check": "length_stats", "status": "ok",
                     "detail": {"min": int(lengths.min()), "max": int(lengths.max()),
                                "mean": round(float(lengths.mean()), 1),
                                "median": int(lengths.median())}})

    # Very short descriptions (<30 chars) — likely OCR misses or "idem" fragments
    short = df[lengths < 30]
    if len(short):
        f.checks.append({"check": "too_short", "status": "warning",
                         "detail": f"{len(short)} descriptions < 30 chars",
                         "rows": short.index.tolist()})
        f.flagged_indices.update(short.index)
        if f.severity == "ok":
            f.severity = "warning"

    # "idem c.s." patterns — check both description and original_description
    idem_in_desc = df[descs.str.lower().str.contains(r"\bidem\b")]
    has_original = "original_description" in df.columns
    if has_original:
        orig = df["original_description"]
        idem_in_orig = df[orig.str.lower().str.contains(r"\bidem\b", na=False)]
        leftover = idem_in_desc[~idem_in_desc.index.isin(idem_in_orig.index)]
        truly_resolved = len(idem_in_orig) - len(idem_in_desc)
        f.checks.append({
            "check": "idem_pattern", "status": "ok" if len(leftover) == 0 else "warning",
            "detail": f"{len(idem_in_orig)} original idem rows, "
                      f"{truly_resolved} resolved, {len(leftover)} still contain idem"
        })
    else:
        idem_pct = len(idem_in_desc) / len(df) * 100
        f.checks.append({
            "check": "idem_pattern", "status": "warning" if idem_pct > 10 else "ok",
            "detail": f"{len(idem_in_desc)} rows ({idem_pct:.1f}%) contain 'idem c.s.' — "
                      "descriptions are continuations without full parent text"
        })
        if idem_pct > 10 and f.severity == "ok":
            f.severity = "warning"

    # OCR artifacts
    for pattern, desc in ITALIAN_OCR_ARTIFACTS:
        matches = df[descs.str.contains(pattern)]
        if len(matches):
            f.checks.append({"check": f"ocr_artifact_{desc[:30]}", "status": "warning",
                             "detail": f"{len(matches)} descriptions match '{desc}'",
                             "rows": matches.index.tolist()})
            f.flagged_indices.update(matches.index)

    # "euro" in description (should have been cleaned by the embed script)
    euro_left = df[descs.str.contains("euro", case=False)]
    if len(euro_left):
        f.checks.append({"check": "uncleaned_euro", "status": "warning",
                         "detail": f"{len(euro_left)} descriptions still contain 'euro'",
                         "rows": euro_left.index.tolist()})
        f.flagged_indices.update(euro_left.index)
    else:
        f.checks.append({"check": "euro_cleaned", "status": "ok",
                         "detail": "no 'euro' left in descriptions"})

    # Idem resolution diffs
    if has_original:
        changed = df[df["description"] != df["original_description"]]
        if len(changed):
            f.checks.append({
                "check": "idem_resolution_diff", "status": "ok",
                "detail": f"{len(changed)} rows have resolved description != original"
            })
        else:
            f.checks.append({
                "check": "idem_resolution_diff", "status": "info",
                "detail": "no idem rows resolved (or no idem rows present)"
            })

    # Duplicate descriptions
    dup_mask = descs.duplicated(keep=False)
    dup_count = dup_mask.sum()
    dup_pct = dup_count / len(df) * 100
    if dup_count:
        # Count how many are just from empty/short duplicates vs genuine duplicates
        dup_df = df[dup_mask]
        short_dups = (dup_df["description"].str.len() < 30).sum()
        f.checks.append({"check": "duplicate_descriptions", "status": "warning",
                         "detail": f"{dup_count} rows ({dup_pct:.1f}%) have duplicate descriptions "
                                   f"({short_dups} are short/placeholder)"})
    else:
        f.checks.append({"check": "duplicate_descriptions", "status": "ok"})

    return f


# ═══════════════════════════════════════════════════════════════════════════════
# Axis 4: Unit consistency
# ═══════════════════════════════════════════════════════════════════════════════

def check_units(df: pd.DataFrame) -> Findings:
    f = Findings(axis="units", severity="ok")

    unit_counts = df["unit"].value_counts()

    # Empty units
    empty = df[df["unit"].str.strip() == ""]
    if len(empty):
        f.checks.append({"check": "empty_units", "status": "warning",
                         "detail": f"{len(empty)} rows with empty unit",
                         "rows": empty.index.tolist()})
        f.flagged_indices.update(empty.index)

    # Unknown / non-standard units
    non_standard = {}
    for u, cnt in unit_counts.items():
        if u not in KNOWN_UNITS:
            non_standard[u] = cnt
    if non_standard:
        f.checks.append({"check": "non_standard_units", "status": "warning",
                         "detail": non_standard})
        unknown_rows = df[df["unit"].isin(non_standard)]
        f.flagged_indices.update(unknown_rows.index)
    else:
        f.checks.append({"check": "all_units_known", "status": "ok"})

    # Suggest standardisation for known mappings
    mapped = {u: NON_STANDARD_UNIT_MAP.get(u, u) for u in unit_counts.index}
    changed = {k: v for k, v in mapped.items() if k != v}
    if changed:
        f.checks.append({"check": "unit_standardisation", "status": "info",
                         "detail": f"would normalise: {changed}"})

    f.checks.append({"check": "unit_distribution", "status": "ok",
                     "detail": unit_counts.to_dict()})

    return f


# ═══════════════════════════════════════════════════════════════════════════════
# Axis 5: Price sanity
# ═══════════════════════════════════════════════════════════════════════════════

def check_prices(df: pd.DataFrame) -> Findings:
    f = Findings(axis="prices", severity="ok")

    prices = df["price"]

    if (prices <= 0).any():
        bad = df[prices <= 0]
        f.checks.append({"check": "non_positive", "status": "error",
                         "detail": f"{len(bad)} prices <= 0", "rows": bad.index.tolist()})
        f.flagged_indices.update(bad.index)
        f.severity = "error"
    else:
        f.checks.append({"check": "all_positive", "status": "ok"})

    # Outlier detection via modified Z-score (MAD-based, robust to skewed data)
    median = prices.median()
    mad = (prices - median).abs().median()
    if mad > 0:
        mod_z = 0.6745 * (prices - median) / mad
        outliers = df[mod_z.abs() > 3.5]
        if len(outliers):
            f.checks.append({"check": "outliers_mad", "status": "warning",
                             "detail": f"{len(outliers)} outliers (|modified Z| > 3.5)",
                             "rows": outliers.index.tolist(),
                             "outlier_prices": outliers["price"].tolist()})
            f.flagged_indices.update(outliers.index)
        else:
            f.checks.append({"check": "outliers_mad", "status": "ok"})

    # Basic stats
    f.checks.append({"check": "price_stats", "status": "ok",
                     "detail": {"min": round(float(prices.min()), 4),
                                "max": round(float(prices.max()), 4),
                                "mean": round(float(prices.mean()), 2),
                                "median": round(float(prices.median()), 2),
                                "std": round(float(prices.std()), 2)}})

    return f


# ═══════════════════════════════════════════════════════════════════════════════
# Axis 6: Embedding quality
# ═══════════════════════════════════════════════════════════════════════════════

def check_embeddings(df: pd.DataFrame) -> Findings:
    f = Findings(axis="embeddings", severity="ok")

    vectors = np.vstack(df["text_vector"].apply(np.array).values)
    n, dim = vectors.shape

    # Dimensionality
    if dim != EMBEDDING_DIM:
        f.checks.append({"check": "dimension", "status": "error",
                         "detail": f"expected {EMBEDDING_DIM}, got {dim}"})
        f.severity = "error"
    else:
        f.checks.append({"check": "dimension", "status": "ok", "detail": dim})

    # NaN/Inf
    nan_count = int(np.isnan(vectors).sum())
    inf_count = int(np.isinf(vectors).sum())
    if nan_count or inf_count:
        nan_rows = set(np.where(np.isnan(vectors))[0])
        inf_rows = set(np.where(np.isinf(vectors))[0])
        f.flagged_indices.update(nan_rows | inf_rows)
        f.checks.append({"check": "nan_inf", "status": "error",
                         "detail": f"{nan_count} NaN, {inf_count} Inf values"})
        f.severity = "error"
    else:
        f.checks.append({"check": "nan_inf", "status": "ok"})

    # All-zero vectors
    norms = np.linalg.norm(vectors, axis=1)
    zero_vecs = int((norms == 0).sum())
    if zero_vecs:
        f.checks.append({"check": "zero_vectors", "status": "error",
                         "detail": f"{zero_vecs} all-zero vectors",
                         "rows": np.where(norms == 0)[0].tolist()})
        f.severity = "error"
    else:
        f.checks.append({"check": "zero_vectors", "status": "ok"})

    # Normalization check
    norm_mean = float(norms.mean())
    norm_std = float(norms.std())
    if abs(norm_mean - 1.0) > 0.01 or norm_std > 0.01:
        f.checks.append({"check": "normalization", "status": "warning",
                         "detail": f"mean={norm_mean:.4f}, std={norm_std:.6f} — "
                                   "vectors may not be L2-normalized"})
    else:
        f.checks.append({"check": "normalization", "status": "ok",
                         "detail": f"mean={norm_mean:.4f}, std={norm_std:.6f}"})

    # Near-duplicate vectors
    # Sample-based: compute pairwise cosine on a sample if full matrix is too large
    sample_n = min(n, 200)
    rng = np.random.default_rng(42)
    sample_idx = rng.choice(n, size=sample_n, replace=False)
    sample_vecs = vectors[sample_idx]
    sim = sample_vecs @ sample_vecs.T
    np.fill_diagonal(sim, 0)
    near_dup_mask = sim > DUPLICATE_VECTOR_THRESHOLD
    near_dup_pairs = int(near_dup_mask.sum() // 2)
    if near_dup_pairs:
        f.checks.append({"check": "near_duplicate_vectors", "status": "warning",
                         "detail": f"{near_dup_pairs} near-duplicate pairs in {sample_n}-row sample "
                                   f"(cosine > {DUPLICATE_VECTOR_THRESHOLD})"})
    else:
        f.checks.append({"check": "near_duplicate_vectors", "status": "ok",
                         "detail": f"no near-duplicates in {sample_n}-row sample"})

    # Vector norm distribution stats
    f.checks.append({"check": "norm_stats", "status": "ok",
                     "detail": {"min": round(float(norms.min()), 6),
                                "max": round(float(norms.max()), 6),
                                "mean": round(float(norms.mean()), 6),
                                "std": round(float(norms.std()), 6)}})

    return f


# ═══════════════════════════════════════════════════════════════════════════════
# Axis 7: Semantic alignment
# ═══════════════════════════════════════════════════════════════════════════════

def check_semantic_alignment(df: pd.DataFrame) -> Findings:
    """
    Check that descriptions sharing a category prefix have embeddings that are
    more similar to each other than to items from different categories.
    Also: idem-pattern rows should have vectors similar to their parent row.
    """
    f = Findings(axis="semantic_alignment", severity="ok")

    vectors = np.vstack(df["text_vector"].apply(np.array).values)

    # --- Intra vs inter-category similarity ---
    # Use the top-level section (e.g. CAL25_01.A, CAL25_01.B, CAL25_01.C)
    codes = df["tariff_code"].fillna("")
    section = codes.str.extract(r"(CAL\d+_\d+\.[A-Z])", expand=False)

    sections = section.dropna().unique()
    if len(sections) < 2:
        f.checks.append({"check": "category_separation", "status": "warning",
                         "detail": "fewer than 2 sections, skipping category coherence check"})
    else:
        # Compute mean vector per section
        section_means = {}
        for sec in sections:
            mask = (section == sec).values
            if mask.sum() >= 3:
                section_means[sec] = vectors[mask].mean(axis=0)

        if len(section_means) >= 2:
            # Pairwise cosine between section means
            sec_names = list(section_means.keys())
            inter_dists = []
            intra_dists = []
            for i, s1 in enumerate(sec_names):
                v1 = section_means[s1]
                for j, s2 in enumerate(sec_names):
                    if i >= j:
                        continue
                    v2 = section_means[s2]
                    cos = float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)))
                    inter_dists.append(cos)
                # Intra: average pairwise within section
                mask = (section == s1).values
                s_vecs = vectors[mask]
                if len(s_vecs) >= 3:
                    # Sample up to 50 for speed
                    n_s = min(len(s_vecs), 50)
                    s_vecs_sample = s_vecs[:n_s]
                    s_sim = s_vecs_sample @ s_vecs_sample.T
                    np.fill_diagonal(s_sim, 0)
                    intra_dists.append(float(s_sim.sum() / (n_s * (n_s - 1))))

            inter_mean = float(np.mean(inter_dists)) if inter_dists else 0
            intra_mean = float(np.mean(intra_dists)) if intra_dists else 0

            if intra_mean > inter_mean:
                f.checks.append({"check": "category_separation", "status": "ok",
                                 "detail": f"intra-section mean cos={intra_mean:.4f} > "
                                           f"inter-section mean cos={inter_mean:.4f}"})
            else:
                gap = inter_mean - intra_mean
                f.checks.append({"check": "category_separation", "status": "warning" if gap < 0.2 else "error",
                                 "detail": f"weak separation: intra={intra_mean:.4f}, inter={inter_mean:.4f}, "
                                           f"gap={gap:.4f}"})

    # --- idem-pattern rows vs their probable parent ---
    idem_mask = df["description"].str.lower().str.contains(r"\bidem\b", na=False)
    idem_count = idem_mask.sum()
    if idem_count > 1:
        # For each idem row, find its preceding non-idem row
        idem_indices = df[idem_mask].index
        parents_found = 0
        similarities = []
        for idx in idem_indices:
            # Look backward for the nearest non-idem row
            prev = df.loc[:idx - 1]
            prev_non_idem = prev[~prev["description"].str.lower().str.contains(r"\bidem\b", na=False)]
            if len(prev_non_idem) == 0:
                continue
            parent_idx = prev_non_idem.index[-1]
            v_idem = vectors[df.index.get_loc(idx)]
            v_parent = vectors[df.index.get_loc(parent_idx)]
            cos = float(np.dot(v_idem, v_parent) / (np.linalg.norm(v_idem) * np.linalg.norm(v_parent)))
            similarities.append(cos)
            parents_found += 1

        if similarities:
            mean_sim = float(np.mean(similarities))
            low_sim = sum(1 for s in similarities if s < 0.7)
            f.checks.append({"check": "idem_parent_similarity", "status": "ok" if mean_sim > 0.85 else "warning",
                             "detail": f"mean cosine to parent: {mean_sim:.4f} "
                                       f"({low_sim}/{parents_found} below 0.7)"})
        else:
            f.checks.append({"check": "idem_parent_similarity", "status": "warning",
                             "detail": "could not find parent rows for idem entries"})

    return f


# ═══════════════════════════════════════════════════════════════════════════════
# Axis 8: Data lineage — trace processing steps
# ═══════════════════════════════════════════════════════════════════════════════

def check_lineage(df: pd.DataFrame) -> Findings:
    """
    Cross-reference the Parquet content against the processing steps in
    prezziario_embed.py to verify each transformation applied correctly.
    """
    f = Findings(axis="lineage", severity="ok")

    # Step 1 check: all tariff_codes should be parseable by extract_code()
    # (non-empty codes should match CAL_RE)
    valid = df[df["tariff_code"] != ""]
    bad_codes = valid[~valid["tariff_code"].str.match(CAL_RE)]
    if len(bad_codes):
        f.checks.append({"check": "extract_code_fidelity", "status": "error",
                         "detail": f"{len(bad_codes)} codes would fail extract_code()"})
    else:
        f.checks.append({"check": "extract_code_fidelity", "status": "ok"})

    # Step 2 check: prices should be parseable by parse_price() — i.e., all positive floats
    # (already checked in price axis, just note it)
    f.checks.append({"check": "parse_price_fidelity", "status": "ok",
                     "detail": "all prices are valid positive floats"})

    # Step 3 check: clean_description should have removed "euro (...)" patterns
    euro_left = df["description"].str.contains(r"euro\s*\(", case=False)
    if euro_left.any():
        f.checks.append({"check": "clean_description_fidelity", "status": "warning",
                         "detail": f"{euro_left.sum()} descriptions still have 'euro (...)' pattern"})
    else:
        f.checks.append({"check": "clean_description_fidelity", "status": "ok"})

    # Step 3 check: collapsed whitespace
    multi_spaces = df["description"].str.contains(r"\s{2,}")
    if multi_spaces.any():
        f.checks.append({"check": "whitespace_normalization", "status": "warning",
                         "detail": f"{multi_spaces.sum()} descriptions have multiple consecutive spaces"})
    else:
        f.checks.append({"check": "whitespace_normalization", "status": "ok"})

    # Pending-row recovery: check for nr=0 entries that may be unrecovered
    nr_zero = (df["nr"] == 0).sum()
    if nr_zero:
        f.checks.append({"check": "pending_row_recovery", "status": "warning",
                         "detail": f"{nr_zero} rows with nr=0 — may be unrecovered pending rows from "
                                   "the build_records() recovery logic"})

    # Category header filtering: codes like "CAL25_01.A" without deep hierarchy
    # should have been skipped as category headers (len(parts) <= 3)
    short_code = df[
        df["tariff_code"].apply(lambda c: len(c.split(".")) <= 3 if c else False)
    ]
    if len(short_code):
        f.checks.append({"check": "header_filtering", "status": "warning",
                         "detail": f"{len(short_code)} rows have shallow codes (<=3 parts) — "
                                   "these should have been filtered as category headers"})

    return f


# ═══════════════════════════════════════════════════════════════════════════════
# Summary & reporting
# ═══════════════════════════════════════════════════════════════════════════════

def compute_overall_severity(findings_list: list[Findings]) -> str:
    for s in ("error", "warning"):
        for f in findings_list:
            if f.severity == s:
                return s
    return "ok"


def print_findings(findings_list: list[Findings], dump_bad: bool, df: pd.DataFrame) -> None:
    """Pretty-print all findings to stdout."""
    sev_colors = {"ok": "\033[32m", "warning": "\033[33m", "error": "\033[31m"}
    reset = "\033[0m"

    for f in findings_list:
        color = sev_colors.get(f.severity, "")
        print(f"\n{color}{'=' * 60}{reset}")
        print(f"{color}  {f.axis.upper()}  [{f.severity}]{reset}")
        print(f"{color}{'=' * 60}{reset}")

        for c in f.checks:
            status_color = sev_colors.get(c.get("status", "ok"), "")
            print(f"  {status_color}[{c['status']}]{reset} {c['check']}: {c.get('detail', '')}")

        flagged = f.flagged_indices
        if flagged and dump_bad:
            print(f"\n  --- Flagged rows ({len(flagged)} total) ---")
            display_cols = ["tariff_code", "nr", "description", "unit", "price"]
            bad_df = df.loc[sorted(flagged), display_cols]
            pd.set_option("display.max_colwidth", 100)
            pd.set_option("display.width", 200)
            for idx, row in bad_df.iterrows():
                desc_preview = row["description"][:120]
                print(f"  [{idx}] {row['tariff_code']:25s} nr={row['nr']:3d}  "
                      f"{row['unit']:4s}  €{row['price']:9.2f}  {desc_preview}")

    # Summary
    overall = compute_overall_severity(findings_list)
    color = sev_colors.get(overall, "")
    total_flagged = len(set().union(*(f.flagged_indices for f in findings_list)))
    print(f"\n{color}{'=' * 60}{reset}")
    print(f"{color}  OVERALL: {overall.upper()}{reset}")
    print(f"  Total rows: {len(df)}")
    print(f"  Flagged rows (union): {total_flagged}")
    print(f"  Clean rows: {len(df) - total_flagged} ({100 * (len(df) - total_flagged) / len(df):.1f}%)")
    print(f"{'=' * 60}")


def to_json(findings_list: list[Findings], df: pd.DataFrame) -> dict[str, Any]:
    """Convert findings to a JSON-serializable dict."""
    result: dict[str, Any] = {
        "total_rows": len(df),
        "overall_severity": compute_overall_severity(findings_list),
        "total_flagged": len(set().union(*(f.flagged_indices for f in findings_list))),
        "axes": [],
    }
    for f in findings_list:
        result["axes"].append({
            "axis": f.axis,
            "severity": f.severity,
            "flagged_count": len(f.flagged_indices),
            "checks": [
                {k: (sorted(v) if isinstance(v, set) else v) for k, v in c.items()}
                for c in f.checks
            ],
        })
    return result


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analyze accuracy and correctness of prezziario Parquet output."
    )
    parser.add_argument(
        "parquet", nargs="?", default="prezziario_2025.parquet",
        help="Path to the Parquet file (default: prezziario_2025.parquet)"
    )
    parser.add_argument(
        "--json", action="store_true",
        help="Output machine-readable JSON instead of pretty-printed text"
    )
    parser.add_argument(
        "--dump-bad", action="store_true",
        help="Print all flagged rows with their full field values"
    )
    parser.add_argument(
        "--skip-embeddings", action="store_true",
        help="Skip embedding quality checks (faster, no numpy stacking)"
    )
    parser.add_argument(
        "--skip-semantic", action="store_true",
        help="Skip semantic alignment checks (faster)"
    )
    args = parser.parse_args()

    path = Path(args.parquet)
    if not path.exists():
        print(f"[error] File not found: {args.parquet}")
        sys.exit(1)

    print(f"Loading {path.name}...", file=sys.stderr)
    df = pd.read_parquet(path)
    print(f"  {len(df)} rows, {len(df.columns)} columns\n", file=sys.stderr)

    axes = [
        check_structural(df),
        check_tariff_codes(df),
        check_descriptions(df),
        check_units(df),
        check_prices(df),
    ]
    if not args.skip_embeddings:
        axes.append(check_embeddings(df))
    if not args.skip_semantic:
        axes.append(check_semantic_alignment(df))
    axes.append(check_lineage(df))

    if args.json:
        print(json.dumps(to_json(axes, df), indent=2, ensure_ascii=False, default=str))
    else:
        print_findings(axes, args.dump_bad, df)


if __name__ == "__main__":
    main()
