#!/usr/bin/env python3
"""
Convert Prezziario OCR JSON to an embeddings Parquet file.

Takes the OCR pipeline output JSON and produces a Parquet file with:
  tariff_code, description, unit, price, text_vector (1024-dim)

Usage:
  python scripts/prezziario_embed.py tmp_extrshortprezziario2025_ocr.json
  python scripts/prezziario_embed.py tmp_extrshortprezziario2025_ocr.json -o prezziario_2025.parquet
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from bs4 import BeautifulSoup

_project_root = Path(__file__).resolve().parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

CODE_RE = re.compile(r"CA[LM]\d+_\S+(?:[.\s]+\S+)*")
NR_RE = re.compile(r"Nr\.\s*(\d+)")
PRICE_IN_DESC_RE = re.compile(r"euro\s*\(([^)]+)\)")

EMBEDDING_BATCH_SIZE = 32


# ═══════════════════════════════════════════════════════════════════════════════
# Step 1: Parse OCR JSON
# ═══════════════════════════════════════════════════════════════════════════════

def parse_ocr_json(json_path: str) -> list[dict]:
    """Extract every table row from all pages into a flat list of records."""
    data = json.loads(Path(json_path).read_text(encoding="utf-8"))
    records: list[dict] = []

    for page in data["pages"]:
        soup = BeautifulSoup(page["text"], "html.parser")
        for row in soup.select("tbody tr"):
            cells = [td.get_text(" ", strip=True) for td in row.find_all("td")]
            if len(cells) >= 4:
                records.append({
                    "page": page["page"],
                    "raw_nr": cells[0],
                    "raw_description": cells[1],
                    "unit": cells[2],
                    "raw_price": cells[3],
                })
    return records


# ═══════════════════════════════════════════════════════════════════════════════
# Step 2: Clean & normalize
# ═══════════════════════════════════════════════════════════════════════════════

def extract_code(raw_nr: str) -> str | None:
    """Pull the tariff code (e.g. CAM26_A00.010.100.A, CAL25_01.A 01.001.001)."""
    m = CODE_RE.search(raw_nr)
    return m.group(0) if m else None


def extract_nr(raw_nr: str) -> int | None:
    """Pull the item number from the first column."""
    m = NR_RE.search(raw_nr)
    return int(m.group(1)) if m else None


def parse_price(raw_price: str) -> float | None:
    """Convert Italian-formatted price string (comma decimal) to float."""
    if not raw_price or not raw_price.strip():
        return None
    try:
        return float(raw_price.strip().replace(",", "."))
    except ValueError:
        return None


# ── Italian number-word parser ──────────────────────────────────────────────
# Greedy decomposition of compound number words (e.g. "duecentotrentaquattro" → 234).
# Handles vowel-dropping ("venti"+ "uno" → "ventuno") via truncated stem variants.

_ITALIAN_DIGITS: dict[str, int] = {
    # Units / teens (complete, no decomposition needed)
    "zero": 0, "uno": 1, "due": 2, "tre": 3, "quattro": 4,
    "cinque": 5, "sei": 6, "sette": 7, "otto": 8, "nove": 9,
    "dieci": 10, "undici": 11, "dodici": 12, "tredici": 13,
    "quattordici": 14, "quindici": 15, "sedici": 16, "diciassette": 17,
    "diciotto": 18, "diciannove": 19,
    # Tens — full form + truncated stem (vowel dropped before -uno/-otto)
    "venti": 20, "vent": 20,
    "trenta": 30, "trent": 30,
    "quaranta": 40, "quarant": 40,
    "cinquanta": 50, "cinquant": 50,
    "sessanta": 60, "sessant": 60,
    "settanta": 70, "settant": 70,
    "ottanta": 80, "ottant": 80,
    "novanta": 90, "novant": 90,
    # Hundreds
    "cento": 100, "cent": 100,
    "duecento": 200,
    "trecento": 300,
    "quattrocento": 400,
    "cinquecento": 500,
    "seicento": 600,
    "settecento": 700,
    "ottocento": 800,
    "novecento": 900,
}

# OCR typos — map to canonical form before parsing
_ITALIAN_TYPO_FIX: dict[str, str] = {
    "duccentosette": "duecentosette",
}

# Cache: word → parsed integer
_italian_cache: dict[str, int] = {}


def _parse_italian_number(word: str) -> int | None:
    """Greedy decomposition of an Italian compound number word."""
    word = word.lower().strip()
    if word in _italian_cache:
        return _italian_cache[word]

    # Fix known OCR typos
    word = _ITALIAN_TYPO_FIX.get(word, word)

    terms = sorted(_ITALIAN_DIGITS.items(), key=lambda kv: -len(kv[0]))

    def decompose(w: str, depth: int = 0) -> int | None:
        if not w:
            return 0
        if depth > 12:  # safety valve
            return None
        for term, val in terms:
            if w.startswith(term):
                rest = decompose(w[len(term):], depth + 1)
                if rest is not None:
                    return val + rest
        return None

    result = decompose(word)
    if result is not None:
        _italian_cache[word] = result
    return result


def _extract_prices_from_desc(desc: str) -> list[float]:
    """Return every price embedded in the description as 'euro (word/digits)'."""
    prices: list[float] = []
    for m in PRICE_IN_DESC_RE.finditer(desc):
        parts = m.group(1).split("/")
        if len(parts) != 2:
            continue
        word = parts[0].strip()
        decimal_str = parts[1].strip()
        integer = _parse_italian_number(word)
        if integer is None or not decimal_str.isdigit():
            continue
        prices.append(integer + int(decimal_str) / (10 ** len(decimal_str)))
    return prices


def clean_description(desc: str) -> str:
    """Remove price text patterns and normalize whitespace."""
    # Remove "euro (word/digits)" patterns
    desc = PRICE_IN_DESC_RE.sub("", desc)
    # Collapse whitespace
    desc = re.sub(r"\s+", " ", desc).strip()
    # Remove leading/trailing punctuation fragments from merges
    desc = desc.strip(".,; ")
    return desc


# ═══════════════════════════════════════════════════════════════════════════════
# Step 2b: Merge page-boundary splits
# ═══════════════════════════════════════════════════════════════════════════════

def merge_page_boundary_splits(raw_records: list[dict]) -> list[dict]:
    """Detect and merge table rows split across page boundaries.

    Two split patterns are recognised:

    1. Legacy (CAL25_ format): the last row of page N has an nr but no tariff
       code, and the first row of page N+1 has a tariff code but no nr.

    2. Modern (CAM26_ format): the last row of page N has descriptive text but
       no tariff code, and the first row of page N+1 carries the code.

    Only data-like rows (non-empty unit on at least one side) are merged;
    category headers pass through unchanged.
    """
    merged: list[dict] = []
    i = 0
    n = len(raw_records)
    merges_done = 0

    while i < n:
        rec_a = raw_records[i]

        if i + 1 >= n:
            merged.append(rec_a)
            i += 1
            continue

        rec_b = raw_records[i + 1]

        nr_a = extract_nr(rec_a["raw_nr"])
        code_a = extract_code(rec_a["raw_nr"])
        nr_b = extract_nr(rec_b["raw_nr"])
        code_b = extract_code(rec_b["raw_nr"])

        desc_a = (rec_a.get("raw_description") or "").strip()
        desc_b = (rec_b.get("raw_description") or "").strip()

        # Pattern 1: legacy CAL25_ format (nr-based)
        legacy_split = (
            nr_a is not None and code_a is None
            and code_b is not None and nr_b is None
        )

        # Pattern 2: modern CAM26_ format (continuation text on page boundary)
        modern_split = (
            code_a is None and code_b is not None
            and len(desc_a) > 10
            and rec_a["page"] != rec_b["page"]
        )

        is_split = legacy_split or modern_split

        if not is_split:
            merged.append(rec_a)
            i += 1
            continue

        unit_a = (rec_a.get("unit") or "").strip()
        unit_b = (rec_b.get("unit") or "").strip()
        if not unit_a and not unit_b:
            merged.append(rec_a)
            i += 1
            continue

        # Merge: raw_nr gets both identifiers so extract_code works
        merged_raw_nr = rec_a["raw_nr"].strip() + " " + (code_b or "")
        merged_desc = (
            rec_a["raw_description"].rstrip() + " "
            + rec_b["raw_description"].lstrip()
        ).strip()
        merged_unit = unit_a if unit_a else unit_b
        merged_price = (
            rec_a["raw_price"] if rec_a["raw_price"].strip()
            else rec_b["raw_price"]
        )

        merged.append({
            "page": rec_a["page"],
            "raw_nr": merged_raw_nr,
            "raw_description": merged_desc,
            "unit": merged_unit,
            "raw_price": merged_price,
        })

        merges_done += 1
        i += 2

    if merges_done:
        print(f"  Page-boundary merges: {merges_done}")
    return merged


# ═══════════════════════════════════════════════════════════════════════════════
# Step 3: Build clean records
# ═══════════════════════════════════════════════════════════════════════════════

def build_records(raw_records: list[dict]) -> list[dict]:
    """Convert raw OCR records into clean (code, description, unit, price) rows."""
    clean: list[dict] = []
    skipped_headers = 0
    skipped_no_price = 0

    # Carry a row that was skipped for lack of price, in case the next row
    # holds its price text as the first embedded "euro (...)".
    pending: dict | None = None

    for rec in raw_records:
        code = extract_code(rec["raw_nr"])
        # Fallback: extract code from description start when it's embedded there
        if not code:
            desc_code = extract_code(rec["raw_description"])
            if desc_code and rec["raw_description"].startswith(desc_code):
                code = desc_code
        nr = extract_nr(rec["raw_nr"])
        col_price = parse_price(rec["raw_price"])
        desc_prices = _extract_prices_from_desc(rec["raw_description"])

        # Determine this row's price
        if desc_prices:
            price = desc_prices[-1]
        else:
            price = col_price

        # ── Recover a pending row from the first embedded price ──────────
        if pending is not None and len(desc_prices) > 1:
            pending["price"] = desc_prices[0]
            euro_idx = rec["raw_description"].lower().find("euro")
            if euro_idx > 0:
                pending["description"] = clean_description(
                    rec["raw_description"][:euro_idx]
                )
            if len(pending["description"]) >= 10:
                clean.append(pending)
            pending = None

        # ── Merge continuation row (no code, no nr) with pending ─────────
        if pending is not None and code is None and nr is None:
            cont_desc = clean_description(rec["raw_description"])
            pending["description"] = (
                pending["description"] + " " + cont_desc
            ).strip()
            pending["price"] = desc_prices[0] if desc_prices else (price or 0.0)
            if len(pending["description"]) >= 10:
                clean.append(pending)
            pending = None
            continue

        # ── Handle no-price rows ─────────────────────────────────────────
        if price is None:
            if code:
                parts = code.split(".")
                if len(parts) <= 3:
                    skipped_headers += 1
                    continue
            # Save as pending — may be recoverable from the next row
            pending = {
                "tariff_code": code or "",
                "nr": nr or 0,
                "description": clean_description(rec["raw_description"]),
                "unit": rec["unit"].strip(),
                "price": 0.0,
            }
            skipped_no_price += 1
            continue

        # Flush any unrecovered pending row
        pending = None

        # ── Detect section headers ─────────────────────────────────────────
        is_header = False
        if code:
            parts = code.split(".")
            if len(parts) <= 3:
                is_header = True

        desc = clean_description(rec["raw_description"])
        if not desc or len(desc) < 10:
            skipped_no_price += 1
            continue

        clean.append({
            "tariff_code": code or "",
            "nr": nr or 0,
            "description": desc,
            "unit": rec["unit"].strip(),
            "price": price,
            "is_section_header": is_header,
        })

    print(f"  Records: {len(clean)}  (skipped {skipped_headers} headers, {skipped_no_price} no-price)")
    return clean


# ═══════════════════════════════════════════════════════════════════════════════
# Step 3b: Resolve "idem c.s." references
# ═══════════════════════════════════════════════════════════════════════════════

def _find_longest_common_sequence(
    a: list[str], b: list[str], min_len: int = 2,
) -> tuple[int, int] | None:
    """Find the longest contiguous subsequence of *a* that also appears
    contiguously in *b*.  Returns (start, end) indices in *a*, or None.

    Ties are broken by preferring the rightmost match in *a* (anchors tend
    to be near the end of the parent description).
    """
    best_len = 0
    best: tuple[int, int] | None = None
    for i in range(len(a)):
        for j in range(len(b)):
            k = 0
            while (i + k < len(a) and j + k < len(b)
                   and a[i + k] == b[j + k]):
                k += 1
            if k >= min_len and k >= best_len:
                best_len = k
                best = (i, i + k)
    return best


def resolve_idem_references(records: list[dict]) -> list[dict]:
    """Resolve 'idem c.s.' (idem come sopra / same as above) references.

    For each row starting with 'idem c.s.', the nearest preceding non-idem
    row with a non-empty tariff_code is the parent.  The parent's description
    text replaces 'idem c.s. ...' and the differentiating suffix after '...'
    is preserved.

    The original cleaned description is stored in a new column
    ``original_description`` for traceability.
    """
    idem_pat = re.compile(r"\bidem\s+c\.?\s*s\.?\b", re.IGNORECASE)
    ellipsis_pat = re.compile(r"\.\.\.\s*")

    resolved: list[dict] = []
    idem_count = 0

    for rec in records:
        desc = rec["description"]

        if not idem_pat.match(desc):
            rec["original_description"] = desc
            resolved.append(rec)
            continue

        idem_count += 1

        parts = ellipsis_pat.split(desc, maxsplit=1)
        child_suffix = parts[1] if len(parts) > 1 else ""

        if not child_suffix.strip():
            rec["original_description"] = desc
            resolved.append(rec)
            continue

        # Find nearest preceding non-idem parent with a real tariff_code
        parent: dict | None = None
        for j in range(len(resolved) - 1, -1, -1):
            p = resolved[j]
            if (not idem_pat.match(p["description"])
                    and p["tariff_code"].strip()):
                parent = p
                break

        if parent is None:
            rec["original_description"] = desc
            resolved.append(rec)
            continue

        parent_words = parent["description"].lower().split()
        child_words = child_suffix.lower().split()

        anchor = _find_longest_common_sequence(parent_words, child_words)

        if anchor is not None:
            p_start, _p_end = anchor
            prefix_words = parent["description"].split()[:p_start]
            if prefix_words:
                new_desc = " ".join(prefix_words) + " " + child_suffix
            else:
                new_desc = child_suffix
        else:
            new_desc = parent["description"] + " " + child_suffix

        new_desc = clean_description(new_desc)

        resolved.append({
            **rec,
            "original_description": rec["description"],
            "description": new_desc,
        })

    print(f"  Idem references resolved: {idem_count}")
    return resolved


# ═══════════════════════════════════════════════════════════════════════════════
# Step 4: Embed descriptions
# ═══════════════════════════════════════════════════════════════════════════════

def embed_descriptions(descriptions: list[str]) -> np.ndarray:
    """Batch-embed descriptions using the Agemem embedding stack."""
    from memory.embedding import EmbeddingModule

    embedder = EmbeddingModule.get_instance()
    print(f"  Model: {embedder.MODEL_NAME}  dim={embedder.EMBEDDING_DIM}")

    all_vectors: list[np.ndarray] = []
    n = len(descriptions)
    n_batches = (n + EMBEDDING_BATCH_SIZE - 1) // EMBEDDING_BATCH_SIZE

    for i in range(0, n, EMBEDDING_BATCH_SIZE):
        batch = descriptions[i : i + EMBEDDING_BATCH_SIZE]
        batch_num = i // EMBEDDING_BATCH_SIZE + 1
        print(f"    Embedding batch {batch_num}/{n_batches} ({len(batch)} items)...")
        vectors = embedder.embed_batch(batch)
        all_vectors.append(vectors)

    result = np.vstack(all_vectors)
    print(f"  Embeddings: shape={result.shape}  {result.nbytes / 1024:.1f} KB")
    return result


# ═══════════════════════════════════════════════════════════════════════════════
# Step 5: Assemble & store Parquet
# ═══════════════════════════════════════════════════════════════════════════════

def save_parquet(
    records: list[dict],
    vectors: np.ndarray,
    output_path: str,
) -> None:
    """Build a DataFrame and write to Parquet."""
    df = pd.DataFrame({
        "tariff_code": [r["tariff_code"] for r in records],
        "nr": [r["nr"] for r in records],
        "description": [r["description"] for r in records],
        "original_description": [
            r.get("original_description", r["description"]) for r in records
        ],
        "unit": [r["unit"] for r in records],
        "price": [r["price"] for r in records],
        "is_section_header": [r.get("is_section_header", False) for r in records],
    })

    # Store vectors as a list column — Parquet handles this natively
    df["text_vector"] = [v.astype(np.float32).tolist() for v in vectors]

    out = Path(output_path)
    df.to_parquet(out, index=False)
    size_kb = out.stat().st_size / 1024
    print(f"  Written: {out.resolve()}  ({size_kb:.1f} KB)")


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert Prezziario OCR JSON to embeddings Parquet.",
    )
    parser.add_argument(
        "input", help="Path to OCR output JSON (e.g. tmp_extrshortprezziario2025_ocr.json)",
    )
    parser.add_argument(
        "-o", "--output", default=None,
        help="Output Parquet path (default: <input_stem>.parquet)",
    )
    parser.add_argument(
        "--no-embeddings", action="store_true",
        help="Skip embedding generation (output CSV-like parquet only)",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"[error] File not found: {args.input}")
        sys.exit(1)

    output_path = args.output or str(input_path.with_suffix(".parquet"))

    print("=" * 60)
    print("Prezziario OCR → Embeddings Parquet")
    print("=" * 60)
    print(f"  Input:  {input_path.name}")
    print(f"  Output: {output_path}")

    print("\n[1/4] Parsing OCR JSON...")
    t0 = time.time()
    raw = parse_ocr_json(args.input)
    print(f"  Raw rows: {len(raw)}  ({time.time() - t0:.1f}s)")

    print("\n[2/6] Merging page-boundary splits...")
    t0 = time.time()
    raw = merge_page_boundary_splits(raw)
    print(f"  Rows after merge: {len(raw)}  ({time.time() - t0:.1f}s)")

    print("\n[3/6] Building clean records...")
    t0 = time.time()
    records = build_records(raw)
    print(f"  Time: {time.time() - t0:.1f}s")

    print("\n[4/6] Resolving idem references...")
    t0 = time.time()
    records = resolve_idem_references(records)
    print(f"  Time: {time.time() - t0:.1f}s")

    if args.no_embeddings:
        print("\n[5/6] Skipping embeddings (--no-embeddings)")
        print("\n[6/6] Saving Parquet...")
        t0 = time.time()
        df = pd.DataFrame({
            "tariff_code": [r["tariff_code"] for r in records],
            "nr": [r["nr"] for r in records],
            "description": [r["description"] for r in records],
            "original_description": [
                r.get("original_description", r["description"]) for r in records
            ],
            "unit": [r["unit"] for r in records],
            "price": [r["price"] for r in records],
            "is_section_header": [r.get("is_section_header", False) for r in records],
        })
        df.to_parquet(output_path, index=False)
        print(f"  Written: {output_path}  ({Path(output_path).stat().st_size / 1024:.1f} KB)")
        print(f"  Time: {time.time() - t0:.1f}s")
        return

    print("\n[5/6] Generating embeddings...")
    t0 = time.time()
    descriptions = [r["description"] for r in records]
    vectors = embed_descriptions(descriptions)
    print(f"  Time: {time.time() - t0:.1f}s")

    print("\n[6/6] Saving Parquet...")
    t0 = time.time()
    save_parquet(records, vectors, output_path)
    print(f"  Time: {time.time() - t0:.1f}s")

    print("\n" + "=" * 60)
    print(f"Done. {len(records)} items → {output_path}")
    price_stats = pd.DataFrame([r["price"] for r in records], columns=["price"])
    print(f"Price range: {price_stats['price'].min():.2f} – {price_stats['price'].max():.2f}")
    print("=" * 60)


if __name__ == "__main__":
    main()
