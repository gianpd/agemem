"""
memory/prezziari_search.py
───────────────────────────
FAISS-based cosine similarity search for prezziari parquet files.

Uses IndexFlatIP on L2-normalized vectors — mathematically identical to
cosine similarity with exact (non-approximate) top-k results.

For corpora up to ~100k vectors:
  - Zero approximation error (100% recall)
  - No training step required
  - Sub-millisecond query latency
  - Memory: dim × N × 4 bytes

Design decisions
────────────────
* Uses the same EmbeddingModule singleton as the prezziari embed script
  so query embeddings come from the identical model (Qwen3-Embedding-0.6B).
* FAISS index is built once on first search and cached in memory.
* Thread-safe: read-only search() on IndexFlatIP is safe for concurrent
  calls after the index is built; a lock guards only lazy initialization.
* Parquet path is configurable via PREZZIARI_PARQUET_PATH env var,
  constructor argument, or the request body.
"""

from __future__ import annotations

import logging
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import pandas as pd

logger = logging.getLogger(__name__)

_DEFAULT_PARQUET_PATH = os.environ.get(
    "PREZZIARI_PARQUET_PATH",
    "Prezzario-Articoli-2026_ocr.parquet",
)


# ──────────────────────────────────────────────────────────────────────────────
# Result dataclass
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class PrezziariMatch:
    """A single search result from the prezziari index."""
    rank: int
    index: int
    tariff_code: str
    description: str
    unit: str
    price: float
    score: float
    score_pct: str
    is_section_header: bool = False

    def to_dict(self) -> dict:
        return {
            "rank": self.rank,
            "index": self.index,
            "tariff_code": self.tariff_code,
            "description": self.description,
            "unit": self.unit,
            "price": self.price,
            "score": self.score,
            "score_pct": self.score_pct,
            "is_section_header": self.is_section_header,
        }


# ──────────────────────────────────────────────────────────────────────────────
# FAISS searcher
# ──────────────────────────────────────────────────────────────────────────────

class PrezziariSearcher:
    """
    FAISS-powered cosine similarity searcher over a prezziari parquet.

    Loads pre-computed embeddings from the parquet's ``text_vector`` column,
    builds a FAISS IndexFlatIP, and exposes ``search()`` for text queries.

    Usage::

        searcher = PrezziariSearcher("prezziario_2025.parquet")
        results = searcher.search("calcestruzzo armato", top_k=3)
        for r in results:
            print(r.tariff_code, r.score_pct)
    """

    def __init__(self, parquet_path: str | Path | None = None) -> None:
        self._parquet_path = Path(parquet_path or _DEFAULT_PARQUET_PATH)
        self._df: Optional[pd.DataFrame] = None
        self._index: Optional["faiss.IndexFlatIP"] = None  # noqa: F821
        self._lock = threading.Lock()
        self._built = False

    # ── Lazy init ──────────────────────────────────────────────────────────

    def _ensure_built(self) -> None:
        """Build the FAISS index from the parquet file on first access."""
        if self._built:
            return

        with self._lock:
            if self._built:
                return

            import faiss
            import pandas as pd

            if not self._parquet_path.exists():
                raise FileNotFoundError(
                    f"Prezziari parquet not found: {self._parquet_path.resolve()}"
                )

            logger.info("Loading prezziari parquet: %s", self._parquet_path)
            self._df = pd.read_parquet(self._parquet_path)

            vectors = np.array(
                self._df["text_vector"].tolist(), dtype=np.float32
            )
            # Vectors are already L2-normalized from the embed script,
            # but re-normalize defensively.
            faiss.normalize_L2(vectors)

            self._index = faiss.IndexFlatIP(vectors.shape[1])
            self._index.add(vectors)
            self._built = True

            logger.info(
                "FAISS index ready: %d vectors, dim=%d, %.0f KB",
                self._index.ntotal,
                vectors.shape[1],
                vectors.nbytes / 1024,
            )

    # ── Search ─────────────────────────────────────────────────────────────

    def search(
        self,
        query_text: str,
        top_k: int = 3,
    ) -> list[PrezziariMatch]:
        """
        Search for the top-k most similar prezziari entries.

        Args:
            query_text: Natural-language description to match against.
            top_k: Number of results to return (default 3).

        Returns:
            List of PrezziariMatch ordered by descending cosine similarity.
        """
        self._ensure_built()

        import faiss

        from memory.embedding import EmbeddingModule

        embedder = EmbeddingModule.get_instance()
        query_vec = embedder.embed_text(query_text)

        q = query_vec.reshape(1, -1).astype(np.float32)
        faiss.normalize_L2(q)

        scores, indices = self._index.search(q, top_k)
        scores = np.clip(scores[0], -1.0, 1.0)
        indices = indices[0]

        results: list[PrezziariMatch] = []
        for rank, (idx, score) in enumerate(zip(indices, scores), start=1):
            row = self._df.iloc[int(idx)]
            results.append(PrezziariMatch(
                rank=rank,
                index=int(idx),
                tariff_code=str(row["tariff_code"]),
                description=str(row["description"]),
                unit=str(row.get("unit", "")),
                price=float(row["price"]),
                score=float(score),
                score_pct=f"{score * 100:.2f}%",
                is_section_header=bool(row.get("is_section_header", False)),
            ))

        return results

    @property
    def ntotal(self) -> int:
        """Number of vectors in the index (0 if not yet built)."""
        if self._index is None:
            return 0
        return self._index.ntotal


# ──────────────────────────────────────────────────────────────────────────────
# Module-level singleton
# ──────────────────────────────────────────────────────────────────────────────

_default_searcher: Optional[PrezziariSearcher] = None


def get_prezziari_searcher(
    parquet_path: str | Path | None = None,
) -> PrezziariSearcher:
    """Get or create the default PrezziariSearcher singleton."""
    global _default_searcher
    if _default_searcher is None:
        _default_searcher = PrezziariSearcher(parquet_path)
    return _default_searcher
