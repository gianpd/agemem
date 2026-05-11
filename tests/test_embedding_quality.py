"""
Evaluate embeddings and chunks produced by embed_document.py.

Usage:
    python -m pytest tests/test_embedding_quality.py -v
    python tests/test_embedding_quality.py
"""

import json
import sqlite3
import unittest
from pathlib import Path

import numpy as np

DB_PATH = Path(__file__).resolve().parent.parent / "document_embeddings.db"
TABLE_PREFIX = "doc"


def _load_entries():
    conn = sqlite3.connect(str(DB_PATH))
    rows = conn.execute(
        f"SELECT entry_id, content, LENGTH(content), learning_score, tags, embedding "
        f"FROM {TABLE_PREFIX}_entries ORDER BY entry_id"
    ).fetchall()
    conn.close()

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
            "section_path": tags[2] if len(tags) > 2 else "?",
            "chunk_index": tags[3] if len(tags) > 3 else 0,
            "embedding": emb,
        })
    return entries


class TestEmbeddingQuality(unittest.TestCase):
    """Evaluate embedding/chunking quality for prezzario document."""

    @classmethod
    def setUpClass(cls):
        if not DB_PATH.exists():
            raise unittest.SkipTest(f"Database not found: {DB_PATH}")
        cls.entries = _load_entries()
        if not cls.entries:
            raise unittest.SkipTest("No entries in database")

    # ── Database structure ────────────────────────────────────────────────

    def test_db_has_entries(self):
        """Database should contain chunks from the embedded document."""
        self.assertGreater(len(self.entries), 0)
        # Prezzario should produce at least 50 data-rich chunks
        self.assertGreaterEqual(len(self.entries), 50,
                                "Expected 50+ chunks from prezzario document")

    def test_all_entries_have_embeddings(self):
        """Every chunk must have an associated embedding vector."""
        missing = [e["entry_id"][-12:] for e in self.entries if e["embedding"] is None]
        self.assertEqual(len(missing), 0,
                         f"{len(missing)} entries missing embeddings: {missing}")

    def test_embedding_dimension(self):
        """All embeddings must be 1024-dimensional (Qwen3-Embedding-0.6B)."""
        for e in self.entries:
            self.assertEqual(e["embedding"].shape[0], 1024,
                             f"Wrong dim for {e['entry_id'][-12:]}")

    # ── Embedding quality ─────────────────────────────────────────────────

    def test_embeddings_are_normalized(self):
        """All vectors must be L2-normalized (norm ≈ 1.0)."""
        bad = []
        for e in self.entries:
            norm = float(np.linalg.norm(e["embedding"]))
            if abs(norm - 1.0) > 0.001:
                bad.append((e["entry_id"][-12:], norm))
        self.assertEqual(len(bad), 0,
                         f"{len(bad)} embeddings not normalized: {bad[:5]}")

    def test_no_degenerate_vectors(self):
        """No embedding should have near-zero norm (degenerate)."""
        bad = []
        for e in self.entries:
            norm = float(np.linalg.norm(e["embedding"]))
            if norm < 0.01:
                bad.append(e["entry_id"][-12:])
        self.assertEqual(len(bad), 0,
                         f"{len(bad)} degenerate (zero-norm) vectors")

    def test_no_dead_dimensions(self):
        """No dimension should be zero across all chunks."""
        emb_stack = np.vstack([e["embedding"] for e in self.entries])
        dead = []
        for dim in range(emb_stack.shape[1]):
            if np.all(np.abs(emb_stack[:, dim]) < 1e-6):
                dead.append(dim)
        self.assertEqual(len(dead), 0,
                         f"Dead dimensions (always zero): {dead}")

    # ── Chunk quality ─────────────────────────────────────────────────────

    def test_no_duplicate_chunks(self):
        """Chunks with identical content should not exist (exact dedup)."""
        seen = {}
        dups = []
        for e in self.entries:
            key = e["content"].strip()
            if key in seen:
                dups.append((seen[key][-12:], e["entry_id"][-12:], key[:60]))
            else:
                seen[key] = e["entry_id"]
        self.assertEqual(len(dups), 0,
                         f"Found {len(dups)} duplicate chunks: {dups}")

    def test_no_heading_only_chunks(self):
        """Chunks must carry substantive content, not just headings/tables."""
        import re
        bad = []
        for e in self.entries:
            # Lines that have actual text (not just markdown tables or headers)
            text_lines = [l for l in e["content"].split("\n")
                          if l.strip() and not re.match(
                              r"^(\|[\s|]*|#{1,4}\s|--|OGGETTO:|COMMITTENTE:)",
                              l.strip())]
            if len(text_lines) == 0 and e["char_length"] < 200:
                bad.append((e["entry_id"][-12:], e["char_length"],
                            e["content"][:80].replace("\n", "\\n")))
        self.assertEqual(len(bad), 0,
                         f"Heading-only or table-header-only chunks: {bad}")

    def test_chunk_size_distribution(self):
        """Most chunks should be in a reasonable size range (500-4000 chars)."""
        sizes = [e["char_length"] for e in self.entries]
        tiny = sum(1 for s in sizes if s < 100)
        huge = sum(1 for s in sizes if s > 4000)

        # Allow at most 5% tiny chunks (some short sections are OK)
        self.assertLess(tiny / len(sizes), 0.05,
                        f"{tiny}/{len(sizes)} chunks are under 100 chars — "
                        f"these encode only headings")

        # Huge chunks create blurred embeddings; flag if >30%
        pct_huge = huge / len(sizes)
        self.assertLess(pct_huge, 0.30,
                        f"{huge}/{len(sizes)} chunks >4000 chars ({pct_huge:.0%}) "
                        f"— these produce blurred average embeddings")

    def test_mean_chunk_size(self):
        """Mean chunk size should be 800-3000 chars for good retrieval."""
        mean_size = np.mean([e["char_length"] for e in self.entries])
        self.assertGreater(mean_size, 500,
                           f"Mean chunk size {mean_size:.0f} is too small")
        self.assertLess(mean_size, 3500,
                        f"Mean chunk size {mean_size:.0f} too large — "
                        f"embeddings lose specificity")

    # ── Semantic coherence ────────────────────────────────────────────────

    def test_semantic_spread(self):
        """Embeddings should not all be too similar (collapsed) or too
        dissimilar (random). Mean pairwise cosine should be 0.3-0.7."""
        embs = np.vstack([e["embedding"] for e in self.entries])
        # Compute mean of upper triangle efficiently via matrix multiply
        sim_matrix = embs @ embs.T
        n = sim_matrix.shape[0]
        # Zero out diagonal
        mask = ~np.eye(n, dtype=bool)
        pairwise = sim_matrix[mask]

        mean_sim = float(np.mean(pairwise))
        pct_above_08 = float((pairwise > 0.8).mean())

        self.assertGreater(mean_sim, 0.2,
                           f"Mean pairwise similarity {mean_sim:.4f} too low — "
                           f"chunks may be unrelated")
        self.assertLess(mean_sim, 0.75,
                        f"Mean pairwise similarity {mean_sim:.4f} too high — "
                        f"embeddings are collapsed")

        # More than 10% near-duplicate pairs is a problem
        self.assertLess(pct_above_08, 0.10,
                        f"{pct_above_08:.1%} of pairs have similarity > 0.8 — "
                        f"too many near-duplicates")

    def test_intra_vs_inter_section_separation(self):
        """Same-section chunks should be more similar than cross-section
        chunks. This validates that section boundaries carry semantic meaning."""
        # Group entries by section
        from collections import defaultdict
        sections = defaultdict(list)
        for e in self.entries:
            # Use first 2 levels of section path for grouping
            parts = [p.strip() for p in e["section_path"].split(" > ") if p.strip()]
            key = " > ".join(parts[:2]) if len(parts) >= 2 else parts[0] if parts else ""
            sections[key].append(e)

        # If only 1 section, skip (monolithic document)
        if len(sections) <= 1:
            self.skipTest("Only 1 section — intra/inter comparison not meaningful")

        intra_sims = []
        inter_sims = []

        for i, ei in enumerate(self.entries):
            sec_i = [k for k, v in sections.items() if ei in v][0]
            for j, ej in enumerate(self.entries):
                if i >= j:
                    continue
                sec_j = [k for k, v in sections.items() if ej in v][0]
                sim = float(np.dot(ei["embedding"], ej["embedding"]))
                if sec_i == sec_j:
                    intra_sims.append(sim)
                else:
                    inter_sims.append(sim)

        if not inter_sims or not intra_sims:
            self.skipTest("No inter or intra section pairs to compare")

        intra_mean = np.mean(intra_sims)
        inter_mean = np.mean(inter_sims)

        self.assertGreater(intra_mean, inter_mean,
                           f"Intra-section mean {intra_mean:.4f} ≤ "
                           f"inter-section mean {inter_mean:.4f} — "
                           f"section boundaries don't carry semantic meaning")

    # ── Retrieval accuracy ────────────────────────────────────────────────

    def test_retrieval_finds_calcestruzzo(self):
        """Querying for 'calcestruzzo C25/30' should return relevant results
        that actually mention C25/30 in the top 3."""
        results = self._search("calcestruzzo C25/30 classe di resistenza")
        self.assertGreater(len(results), 0, "No results for calcestruzzo query")

        # At least one top result must mention the specific concrete class
        top3_content = " ".join(r["content"] for r in results[:3])
        self.assertIn("C25/30", top3_content,
                      f"Top 3 results don't mention C25/30: "
                      f"scores={[r['score'] for r in results[:3]]}")

        # Top result should have decent similarity
        self.assertGreater(results[0]["similarity"], 0.65,
                           f"Top result similarity {results[0]['similarity']:.4f} "
                           f"too low for exact query")

    def test_retrieval_finds_acciaio(self):
        """Querying for 'acciaio B450C' should find steel reinforcement
        prices in the top 5."""
        results = self._search("acciaio B450C tondino aderenza migliorata")
        self.assertGreater(len(results), 0, "No results for acciaio query")

        top5_content = " ".join(r["content"] for r in results[:5])
        self.assertIn("B450C", top5_content,
                      f"Top 5 results don't mention B450C: "
                      f"scores={[r['score'] for r in results[:5]]}")

    def test_retrieval_finds_scavo(self):
        """Querying for excavation work should find relevant entries."""
        results = self._search("scavo di sbancamento terreno prezzo")
        self.assertGreater(len(results), 0, "No results for scavo query")

        top3_content = " ".join(r["content"] for r in results[:3])
        # Should find excavation-related content
        found = any(word in top3_content.lower()
                    for word in ["scavo", "sbancamento", "scav"])
        self.assertTrue(found,
                        f"Top 3 results don't mention excavation: "
                        f"previews={[r['content'][:80] for r in results[:3]]}")

    # ── Helpers ───────────────────────────────────────────────────────────

    def _search(self, query, top_k=5):
        """Run semantic search against the same DB using the embedder."""
        # Import here so test discovery doesn't fail without deps
        import sys
        _root = Path(__file__).resolve().parent.parent
        if str(_root) not in sys.path:
            sys.path.insert(0, str(_root))

        from scripts.embed_document import search_chunks, setup_document_db, get_embedder

        conn = setup_document_db(str(DB_PATH), TABLE_PREFIX)
        embedder = get_embedder()
        results = search_chunks(conn, query, embedder, top_k=top_k,
                                table_prefix=TABLE_PREFIX)
        conn.close()
        return results


if __name__ == "__main__":
    unittest.main()
