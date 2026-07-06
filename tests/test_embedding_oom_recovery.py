"""
Offline tests for GPU OOM recovery in memory/embedding.py.

Verifies that a CUDA out-of-memory releases PyTorch's cached allocator
memory so subsequent embeds are not wedged for the lifetime of the
process. No GPU and no network are required: the model and
torch.cuda.* are mocked.

Usage:
    python -m unittest tests.test_embedding_oom_recovery -v
    python -m pytest tests/test_embedding_oom_recovery.py -v
"""

import unittest
from unittest import mock

from memory.embedding import EmbeddingModule


def _oom_error(msg: str = "CUDA out of memory. Tried to allocate 2.00 GiB") -> RuntimeError:
    return RuntimeError(msg)


class _FakeModel:
    """Stand-in for SentenceTransformer whose encode() always OOMs."""

    def __init__(self, error: Exception) -> None:
        self._error = error
        self.encode = mock.Mock(side_effect=error)


def _make_module(error: Exception) -> EmbeddingModule:
    """Build an EmbeddingModule with a fake model, bypassing __init__
    (which would configure the HuggingFace cache and require the model)."""
    mod = EmbeddingModule.__new__(EmbeddingModule)
    mod._cache_path = None
    mod._model = _FakeModel(error)
    return mod


class TestEmbeddingOOMRecovery(unittest.TestCase):
    """After a CUDA OOM, the allocator cache must be released so the
    process can recover instead of failing every subsequent embed."""

    def test_embed_text_releases_cuda_cache_on_oom(self):
        mod = _make_module(_oom_error())

        with mock.patch("torch.cuda.is_available", return_value=True), \
                mock.patch("torch.cuda.empty_cache") as mock_empty:
            with self.assertRaises(RuntimeError) as ctx:
                mod.embed_text("a" * 100)

        self.assertIn("GPU OOM", str(ctx.exception))
        mock_empty.assert_called_once()

    def test_embed_batch_releases_cuda_cache_on_oom(self):
        # batch of 2 avoids the len==1 single-text shortcut
        mod = _make_module(_oom_error())

        with mock.patch("torch.cuda.is_available", return_value=True), \
                mock.patch("torch.cuda.empty_cache") as mock_empty:
            with self.assertRaises(RuntimeError):
                mod.embed_batch(["alpha", "beta"])

        mock_empty.assert_called_once()

    def test_non_oom_runtime_error_does_not_release_cache(self):
        # An unrelated RuntimeError must NOT trigger cache release, so the
        # success/normal-error path stays untouched.
        mod = _make_module(RuntimeError("something else broke"))

        with mock.patch("torch.cuda.is_available", return_value=True), \
                mock.patch("torch.cuda.empty_cache") as mock_empty:
            with self.assertRaises(RuntimeError):
                mod.embed_text("hi")

        mock_empty.assert_not_called()

    def test_no_cuda_still_raises_without_crashing(self):
        # On a CPU-only host the helper is a no-op but the OOM still
        # propagates to the caller's fallback chain.
        mod = _make_module(_oom_error())

        with mock.patch("torch.cuda.is_available", return_value=False), \
                mock.patch("torch.cuda.empty_cache") as mock_empty:
            with self.assertRaises(RuntimeError) as ctx:
                mod.embed_text("hi")

        self.assertIn("GPU OOM", str(ctx.exception))
        mock_empty.assert_not_called()


if __name__ == "__main__":
    unittest.main()
