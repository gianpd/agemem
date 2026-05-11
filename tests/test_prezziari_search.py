"""
tests/test_prezziari_search.py
───────────────────────────────
Unit tests for the FAISS prezziari search service.
"""

from __future__ import annotations

import os
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import numpy as np


class TestPrezziariMatch(unittest.TestCase):
    """PrezziariMatch dataclass serialization."""

    def test_to_dict(self):
        from memory.prezziari_search import PrezziariMatch

        m = PrezziariMatch(
            rank=1, index=0, tariff_code="CAL25_01.001",
            description="Test item", unit="m2", price=10.50,
            score=0.95, score_pct="95.00%",
        )
        d = m.to_dict()
        self.assertEqual(d["rank"], 1)
        self.assertEqual(d["tariff_code"], "CAL25_01.001")
        self.assertEqual(d["score"], 0.95)
        self.assertEqual(d["price"], 10.50)


class TestPrezziariSearcher(unittest.TestCase):
    """Core searcher: build, search, concurrency."""

    def setUp(self):
        import faiss
        import pandas as pd

        # Create a mini parquet with known embeddings
        self.tmpdir = tempfile.mkdtemp()
        self.parquet_path = os.path.join(self.tmpdir, "test.parquet")

        np.random.seed(42)
        self.n_vectors = 50
        self.dim = 8  # small dim for fast tests

        vectors = np.random.randn(self.n_vectors, self.dim).astype(np.float32)
        faiss.normalize_L2(vectors)

        df = pd.DataFrame({
            "tariff_code": [f"CODE_{i:03d}" for i in range(self.n_vectors)],
            "nr": list(range(self.n_vectors)),
            "description": [f"Item description number {i}" for i in range(self.n_vectors)],
            "original_description": [f"Item description number {i}" for i in range(self.n_vectors)],
            "unit": ["m2"] * self.n_vectors,
            "price": [float(i * 10) for i in range(self.n_vectors)],
            "text_vector": [v.tolist() for v in vectors],
        })
        df.to_parquet(self.parquet_path, index=False)

        # Save vectors for test verification
        self.vectors = vectors
        self.df = df

    def tearDown(self):
        import shutil
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_build_index(self):
        from memory.prezziari_search import PrezziariSearcher

        searcher = PrezziariSearcher(self.parquet_path)
        # Force build
        searcher._ensure_built()
        self.assertEqual(searcher.ntotal, self.n_vectors)

    def test_search_returns_top_k(self):
        from memory.prezziari_search import PrezziariSearcher

        # Mock the embedder to return a known vector
        with patch("memory.embedding.EmbeddingModule") as mock_emb:
            # Query with the exact first vector -> should get itself as top match
            mock_embedder = MagicMock()
            mock_embedder.embed_text.return_value = self.vectors[0].copy()
            mock_emb.get_instance.return_value = mock_embedder

            searcher = PrezziariSearcher(self.parquet_path)
            results = searcher.search("test query", top_k=3)

            self.assertEqual(len(results), 3)
            # First result should be the exact match (cosine sim ~1.0)
            self.assertAlmostEqual(results[0].score, 1.0, places=3)
            self.assertEqual(results[0].tariff_code, "CODE_000")
            self.assertEqual(results[0].rank, 1)

    def test_search_respects_top_k(self):
        from memory.prezziari_search import PrezziariSearcher

        with patch("memory.embedding.EmbeddingModule") as mock_emb:
            mock_embedder = MagicMock()
            mock_embedder.embed_text.return_value = self.vectors[0].copy()
            mock_emb.get_instance.return_value = mock_embedder

            searcher = PrezziariSearcher(self.parquet_path)

            for k in [1, 5, 10]:
                results = searcher.search("test", top_k=k)
                self.assertEqual(len(results), k, f"top_k={k}")

    def test_file_not_found(self):
        from memory.prezziari_search import PrezziariSearcher

        searcher = PrezziariSearcher("/nonexistent/path.parquet")
        with self.assertRaises(FileNotFoundError):
            searcher._ensure_built()

    def test_ntotal_before_build(self):
        from memory.prezziari_search import PrezziariSearcher

        searcher = PrezziariSearcher(self.parquet_path)
        self.assertEqual(searcher.ntotal, 0)

    def test_concurrent_build_is_safe(self):
        import threading
        from memory.prezziari_search import PrezziariSearcher

        searcher = PrezziariSearcher(self.parquet_path)
        errors = []

        def build():
            try:
                searcher._ensure_built()
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=build) for _ in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual(len(errors), 0)
        self.assertEqual(searcher.ntotal, self.n_vectors)

    def test_result_to_dict_matches_schema(self):
        from memory.prezziari_search import PrezziariSearcher

        with patch("memory.embedding.EmbeddingModule") as mock_emb:
            mock_embedder = MagicMock()
            mock_embedder.embed_text.return_value = self.vectors[5].copy()
            mock_emb.get_instance.return_value = mock_embedder

            searcher = PrezziariSearcher(self.parquet_path)
            results = searcher.search("test", top_k=1)

            d = results[0].to_dict()
            self.assertIn("rank", d)
            self.assertIn("index", d)
            self.assertIn("tariff_code", d)
            self.assertIn("description", d)
            self.assertIn("unit", d)
            self.assertIn("price", d)
            self.assertIn("score", d)
            self.assertIn("score_pct", d)
            # score_pct should be a formatted percentage string
            self.assertIn("%", d["score_pct"])
