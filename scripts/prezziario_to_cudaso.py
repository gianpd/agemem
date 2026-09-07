#!/usr/bin/env python3
"""
Calibration / dry-run for the CUDASO prezziario collector.

Reads the OCR'd prezziario parquet (with text_vector), embeds a small set of
canonical "pure material" Italian queries per tag with the SAME model used to
build the parquet (Qwen/Qwen3-Embedding-0.6B), and prints — per tag — the
distribution of cosine similarities, accepted-unit histograms, and price
histograms AFTER each hard gate.

This is the "think before coding" gate from
docs/prezziario_semantic_plan.md (phase 1e). It writes NOTHING to the DB and
emits NO parquet. Thresholds are human-confirmed here before being frozen.

Usage:
    uv run python scripts/prezziario_to_cudaso.py
    uv run python scripts/prezziario_to_cudaso.py --parquet Prezzario-Articoli-2026_ocr.parquet
    uv run python scripts/prezziario_to_cudaso.py --top-k-for-each-tag 5   # show best matches
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from memory.embedding import EmbeddingModule  # noqa: E402

# ═══════════════════════════════════════════════════════════════════════════════
# Canonical queries — short, pure-material Italian descriptions.
# Kept in a separate JSON at build time for reproducibility; inlined here so the
# dry-run is self-contained.
# ═══════════════════════════════════════════════════════════════════════════════

CANONICAL_QUERIES: dict[str, list[str]] = {
    "STEEL_REBAR": [
        "tondino d'acciaio per cemento armato, prezzo al kg",
        "barra d'acciaio B450C, fornitura al kg",
        "rete elettrosaldata d'acciaio, prezzo al kg",
        "acciaio da cemento armato, fornitura al chilogrammo",
    ],
    "CEMENT": [
        "cemento Portland fornitura al kg",
        "cemento in sacchi da 25 kg, prezzo al kg",
        "legante idraulico cementizio al kg",
    ],
    "CONCRETE_READYMIX": [
        "calcestruzzo preconfezionato pronto getto, prezzo al metro cubo",
        "cls Rck 25/30 fornitura in betonella, al metro cubo",
        "calcestruzzo strutturale C25/30, al mc",
    ],
    "TIMBER": [
        "legno massiccio da costruzione, prezzo al metro cubo",
        "tavola di abete segata, al mc",
        "legno lamellare glulam, al mc",
    ],
    "PVC_PIPE": [
        "tubo in PVC per scarichi, prezzo al metro lineare",
        "tubazione PVC per acquedotto, al metro",
        "tubo PVC corrugato per drenaggio, al metro",
    ],
    "BRICK_BLOCK": [
        "mattone forato in laterizio, prezzo al pezzo",
        "blocco in laterizio per muratura, al pezzo",
        "blocco calcestruzzo forato, al pezzo",
    ],
    "AGGREGATES": [
        "sabbia di cava, prezzo al metro cubo",
        "ghiaia lavata per calcestruzzo, al mc",
        "pietrisco frantumato, al mc",
    ],
    "BITUMEN": [
        "membrana bituminosa di impermeabilizzazione, prezzo al mq",
        "biferro modificato bituminoso, al mq",
        "guaina bituminosa armata, al metro quadro",
    ],
    "INSULATION_MW": [
        "pannello di lana di roccia isolante, prezzo al mq",
        "isolante in lana minerale, al mq",
        "pannello fibra minerale per cappotto, al metro quadro",
    ],
}

# Accepted raw units and their normalization to a canonical unit per tag.
# Price range is expressed in the CANONICAL unit.
ACCEPT_RULES: dict[str, dict] = {
    "STEEL_REBAR": {
        "units": {"kg": ("EUR/kg", 1.0), "100 kg": ("EUR/kg", 1 / 100.0), "t": ("EUR/kg", 1 / 1000.0)},
        "range": (0.30, 5.00),
    },
    "CEMENT": {
        "units": {"kg": ("EUR/kg", 1.0), "100 kg": ("EUR/kg", 1 / 100.0)},
        "range": (0.03, 1.00),
    },
    "CONCRETE_READYMIX": {
        "units": {"mc": ("EUR/m³", 1.0), "m³": ("EUR/m³", 1.0), "m3": ("EUR/m³", 1.0)},
        "range": (40.0, 400.0),
    },
    "TIMBER": {
        "units": {"mc": ("EUR/m³", 1.0), "m³": ("EUR/m³", 1.0), "m3": ("EUR/m³", 1.0)},
        "range": (50.0, 2000.0),
    },
    "PVC_PIPE": {
        "units": {"m": ("EUR/m", 1.0), "ml": ("EUR/m", 1.0)},
        "range": (1.0, 500.0),
    },
    "BRICK_BLOCK": {
        "units": {"cad": ("EUR/pz", 1.0), "n.": ("EUR/pz", 1.0), "nr": ("EUR/pz", 1.0), "n": ("EUR/pz", 1.0)},
        "range": (0.05, 20.0),
    },
    "AGGREGATES": {
        "units": {"mc": ("EUR/m³", 1.0), "m³": ("EUR/m³", 1.0), "m3": ("EUR/m³", 1.0)},
        "range": (5.0, 200.0),
    },
    "BITUMEN": {
        "units": {"mq": ("EUR/m²", 1.0), "m²": ("EUR/m²", 1.0), "m2": ("EUR/m²", 1.0)},
        "range": (2.0, 60.0),
    },
    "INSULATION_MW": {
        "units": {"mq": ("EUR/m²", 1.0), "m²": ("EUR/m²", 1.0), "m2": ("EUR/m²", 1.0)},
        "range": (2.0, 80.0),
    },
}

TOP_K_CANDIDATES = 200   # broaden with cosine, then filter down with gates


# ═══════════════════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════════════════

def pct(arr: np.ndarray, q: float) -> float:
    if len(arr) == 0:
        return float("nan")
    return float(np.percentile(arr, q))


def print_rule() -> None:
    print("─" * 78)


def describe_prices(prices: np.ndarray) -> str:
    if len(prices) == 0:
        return "(none)"
    return (
        f"n={len(prices):4d}  "
        f"min={prices.min():.2f}  p25={pct(prices,25):.2f}  "
        f"p50={np.median(prices):.2f}  p75={pct(prices,75):.2f}  "
        f"max={prices.max():.2f}"
    )


# ═══════════════════════════════════════════════════════════════════════════════
# Per-tag calibration
# ═══════════════════════════════════════════════════════════════════════════════

def calibrate_tag(
    tag: str,
    df: pd.DataFrame,
    parquet_vectors: np.ndarray,
    q_vecs: np.ndarray,
    *,
    show_top: int = 0,
) -> dict:
    """Run the full gate pipeline for one tag and print distributions.

    Returns a summary dict for the final cross-tag table.
    """
    rule = ACCEPT_RULES[tag]
    accepted_units = set(rule["units"].keys())
    lo, hi = rule["range"]

    # Cosine = dot product (both sides L2-normalized).
    query_vec = q_vecs.mean(axis=0)
    query_vec = query_vec / (np.linalg.norm(query_vec) + 1e-12)
    sims = parquet_vectors @ query_vec

    print_rule()
    print(f"  TAG: {tag}")
    print(f"  queries: {len(CANONICAL_QUERIES[tag])}  "
          f"| accepted units: {sorted(accepted_units)}  "
          f"| range: [{lo}, {hi}] {list(rule['units'].values())[0][0]}")
    print_rule()

    # --- Stage A: top-K by cosine (before any gate) ---
    k = min(TOP_K_CANDIDATES, len(df))
    top_idx = np.argpartition(-sims, k - 1)[:k]
    top_idx = top_idx[np.argsort(-sims[top_idx])]
    print(f"  [A] top-{k} by cosine:")
    print(f"      sim p10={pct(sims[top_idx],10):.3f}  "
          f"p50={np.median(sims[top_idx]):.3f}  "
          f"p90={pct(sims[top_idx],90):.3f}  "
          f"max={sims[top_idx].max():.3f}")

    # --- Stage B: unit gate ---
    top_rows = df.iloc[top_idx].copy()
    top_rows["_sim"] = sims[top_idx]
    top_rows["_unit"] = top_rows["unit"].str.strip()
    print(f"  [B] unit distribution in top-{k}:")
    unit_counts = top_rows["_unit"].value_counts()
    # Show accepted units explicitly + top other units
    shown = set()
    for u in sorted(accepted_units):
        if u in unit_counts.index:
            print(f"      ✓ {u:<8} {unit_counts[u]}")
            shown.add(u)
    other = unit_counts[~unit_counts.index.isin(accepted_units)].head(8)
    for u, c in other.items():
        print(f"      · {u:<8} {c}")
        shown.add(u)
    if len(unit_counts) > len(shown):
        print(f"      · ({len(unit_counts) - len(shown)} more unit types)")

    accepted_mask = top_rows["_unit"].isin(accepted_units).values
    after_unit = top_rows[accepted_mask]
    print(f"      → kept after unit gate: {len(after_unit)}")

    if len(after_unit) == 0:
        print("  [C] price gate: SKIPPED (no rows survived unit gate)")
        print("  [D] ✗ NO DATA for this tag — review queries / accepted units")
        return {
            "tag": tag, "n_top": int(k), "n_after_unit": 0, "n_kept": 0,
            "sim_p50_top": float(np.median(sims[top_idx])),
            "median_price": float("nan"),
        }

    # --- Stage C: price gate (in canonical unit) ---
    norm_prices = np.array([
        row["price"] * rule["units"][row["_unit"]][1]
        for _, row in after_unit.iterrows()
    ])
    in_range = (norm_prices >= lo) & (norm_prices <= hi)
    kept = after_unit[in_range].copy()
    kept["_norm_price"] = norm_prices[in_range]
    print(f"  [C] normalized price {list(rule['units'].values())[0][0]}:")
    print(f"      all-after-unit: {describe_prices(norm_prices)}")
    if (~in_range).sum() > 0:
        print(f"      rejected by range [{lo},{hi}]: {int((~in_range).sum())}  "
              f"(min_outlier={norm_prices[~in_range].min():.2f}, "
              f"max_outlier={norm_prices[~in_range].max():.2f})")

    print(f"  [D] KEPT: {len(kept)}")
    if len(kept) > 0:
        print(f"      kept prices : {describe_prices(kept['_norm_price'].values)}")
        print(f"      kept sim    : p10={pct(kept['_sim'],10):.3f}  "
              f"p50={kept['_sim'].median():.3f}  "
              f"p90={pct(kept['_sim'],90):.3f}")
        med = float(kept["_norm_price"].median())
        print(f"      ★ median price (would upsert): {med:.2f} "
              f"{list(rule['units'].values())[0][0]}")
        if show_top > 0:
            print(f"      — top {show_top} kept rows —")
            for _, row in kept.head(show_top).iterrows():
                print(f"        sim={row['_sim']:.3f}  {row['_norm_price']:8.2f} "
                      f"{row['_unit']:<5}  {row['tariff_code']:<28} "
                      f"{row['description'][:60]}")
    else:
        print("  [D] ✗ NO DATA for this tag — review price range or queries")

    return {
        "tag": tag,
        "n_top": int(k),
        "n_after_unit": int(len(after_unit)),
        "n_kept": int(len(kept)),
        "sim_p50_top": float(np.median(sims[top_idx])),
        "sim_p50_kept": float(kept["_sim"].median()) if len(kept) else float("nan"),
        "median_price": float(kept["_norm_price"].median()) if len(kept) else float("nan"),
        "unit": list(rule["units"].values())[0][0],
    }


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--parquet", default="Prezzario-Articoli-2026_ocr.parquet",
        help="Path to the OCR'd prezziario parquet with text_vector column.",
    )
    ap.add_argument(
        "--show-top", type=int, default=5,
        help="Print this many top kept rows per tag (0 = none).",
    )
    ap.add_argument(
        "--queries-json", default=None,
        help="Optional path to write the canonical queries used (for audit).",
    )
    args = ap.parse_args()

    parquet_path = Path(args.parquet)
    if not parquet_path.exists():
        print(f"[error] parquet not found: {args.parquet}", file=sys.stderr)
        sys.exit(1)

    if args.queries_json:
        Path(args.queries_json).write_text(
            json.dumps(CANONICAL_QUERIES, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"[audit] canonical queries written to {args.queries_json}", file=sys.stderr)

    print("═" * 78)
    print("  PREZZIARIO → CUDASO  (DRY-RUN / CALIBRATION)")
    print("  phase 1e of docs/prezziario_semantic_plan.md")
    print("═" * 78)

    # --- Load parquet, drop section headers, stack vectors ---
    print(f"\n[1/3] Loading {parquet_path.name} ...", file=sys.stderr)
    df = pd.read_parquet(parquet_path)
    df = df[~df["is_section_header"]].reset_index(drop=True)
    print(f"  data rows (excl. headers): {len(df)}", file=sys.stderr)

    print("\n[2/3] Stacking text_vectors into matrix ...", file=sys.stderr)
    parquet_vectors = np.vstack(df["text_vector"].apply(np.array).values).astype(np.float32)
    # Re-normalize defensively (parquet writer may have introduced tiny drift).
    norms = np.linalg.norm(parquet_vectors, axis=1, keepdims=True)
    parquet_vectors = parquet_vectors / np.maximum(norms, 1e-12)
    print(f"  matrix: {parquet_vectors.shape}  dtype={parquet_vectors.dtype}",
          file=sys.stderr)

    # --- Embed canonical queries with the SAME model ---
    print("\n[3/3] Embedding canonical queries ...", file=sys.stderr)
    embedder = EmbeddingModule.get_instance()
    print(f"  model: {embedder.MODEL_NAME}  dim={embedder.EMBEDDING_DIM}",
          file=sys.stderr)
    all_queries = [q for qs in CANONICAL_QUERIES.values() for q in qs]
    q_vecs_all = embedder.embed_batch(all_queries)  # already normalized

    # Slice back to per-tag
    summaries: list[dict] = []
    cursor = 0
    for tag, qs in CANONICAL_QUERIES.items():
        q_vecs = q_vecs_all[cursor:cursor + len(qs)]
        cursor += len(qs)
        print()
        s = calibrate_tag(
            tag, df, parquet_vectors, q_vecs,
            show_top=args.show_top,
        )
        summaries.append(s)

    # --- Cross-tag summary table ---
    print()
    print("═" * 78)
    print("  SUMMARY")
    print("═" * 78)
    sdf = pd.DataFrame(summaries)
    cols = ["tag", "n_top", "n_after_unit", "n_kept",
            "sim_p50_top", "sim_p50_kept", "median_price", "unit"]
    print(sdf[cols].to_string(index=False))
    print()
    print("  gates: n_kept>=3 AND sim_p50_kept>=0.55 → would upsert")
    accept = sdf[(sdf["n_kept"] >= 3) & (sdf["sim_p50_kept"] >= 0.55)]
    reject = sdf[~sdf.index.isin(accept.index)]
    print(f"  ✓ ACCEPT ({len(accept)}): {', '.join(accept['tag'])}")
    if len(reject):
        print(f"  ✗ REJECT ({len(reject)}): {', '.join(reject['tag'])}")
    print()
    print("  NOTE: eyeball the 'top kept rows' above. If descriptions look like")
    print("  whole-work bundles (not pure materials), raise the sim floor or")
    print("  tighten the price range. No thresholds are frozen by this run.")


if __name__ == "__main__":
    main()
