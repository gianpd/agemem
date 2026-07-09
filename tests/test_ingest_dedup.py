#!/usr/bin/env python3
"""
Offline test for content-based corpus dedup in ingest.write_document.

Verifies that uploading the same content under a different filename does NOT
create a duplicate corpus entry (the documented bug), while genuinely
different content still creates a new entry.

Run:  uv run python tests/test_ingest_dedup.py
"""

import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ingest.ingest import write_document  # noqa: E402

LABELS = {"description": "test"}
FAILED = []


def check(name, cond, detail=""):
    status = "PASS" if cond else "FAIL"
    print(f"  [{status}] {name}" + (f"  -- {detail}" if detail and not cond else ""))
    if not cond:
        FAILED.append(name)


def write_source(dirpath: Path, name: str, content: bytes) -> Path:
    p = dirpath / name
    p.write_bytes(content)
    return p


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp_corpus, tempfile.TemporaryDirectory() as tmp_src:
        corpus = Path(tmp_corpus)
        src = Path(tmp_src)

        print("=" * 60)
        print("TEST: content-based dedup in write_document()")
        print("=" * 60)

        # --- Setup: ingest "report.pdf" with content A ---
        report = write_source(src, "report.pdf", b"IDENTICAL-CONTENT-A")
        out1 = write_document(report, "# Report", [], {}, "document", LABELS, target_corpus=corpus)
        id1 = out1.stem
        n_after_first = len(list(corpus.glob("*.md")))
        check("first ingest writes exactly one file", n_after_first == 1, f"got {n_after_first}")

        # --- Scenario 2: same content, DIFFERENT filename -> must NOT duplicate ---
        copy = write_source(src, "copy.pdf", b"IDENTICAL-CONTENT-A")
        out2 = write_document(copy, "# Copy", [], {}, "document", LABELS, target_corpus=corpus)
        id2 = out2.stem
        n_after_dup = len(list(corpus.glob("*.md")))
        check("duplicate content reuses existing doc_id", id2 == id1,
              f"expected {id1}, got {id2}")
        check("no second file written for duplicate content", n_after_dup == 1,
              f"got {n_after_dup}")

        # --- Scenario 1: same content, SAME filename -> idempotent, no new file ---
        report_again = write_source(src, "report.pdf", b"IDENTICAL-CONTENT-A")
        out3 = write_document(report_again, "# Report", [], {}, "document", LABELS, target_corpus=corpus)
        n_after_resend = len(list(corpus.glob("*.md")))
        check("re-send of identical file stays at one entry", n_after_resend == 1,
              f"got {n_after_resend}")
        check("re-send returns same doc_id", out3.stem == id1)

        # --- Negative: genuinely different content -> new entry ---
        other = write_source(src, "other.pdf", b"COMPLETELY-DIFFERENT-CONTENT-B")
        out4 = write_document(other, "# Other", [], {}, "document", LABELS, target_corpus=corpus)
        id4 = out4.stem
        n_after_new = len(list(corpus.glob("*.md")))
        check("different content creates a new entry", n_after_new == 2,
              f"got {n_after_new}")
        check("different content has distinct doc_id", id4 != id1)

        # --- Suffix invariant: returned doc_ids end in the content md5[:6] ---
        import hashlib
        expect_suffix_a = hashlib.md5(b"IDENTICAL-CONTENT-A").hexdigest()[:6]
        expect_suffix_b = hashlib.md5(b"COMPLETELY-DIFFERENT-CONTENT-B").hexdigest()[:6]
        check("doc_id for content A embeds its md5 suffix", id1.endswith(f"_{expect_suffix_a}"))
        check("doc_id for content B embeds its md5 suffix", id4.endswith(f"_{expect_suffix_b}"))

    print("\n" + "=" * 60)
    if FAILED:
        print(f"FAIL: {len(FAILED)} test(s) failed: {FAILED}")
        return 1
    print("All dedup tests passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
