"""
tests/test_llm_client_edge_cases.py
───────────────────────────────────
Tests for edge case finish reasons in the LLM streaming client.
"""

import unittest
from unittest.mock import MagicMock

from agents.llm_client import LLMClient


def _make_chunk(content=None, finish_reason=None, tool_calls=None):
    """Build a mock OpenAI streaming chunk."""
    chunk = MagicMock()
    chunk.usage = None

    delta = MagicMock()
    delta.content = content
    delta.tool_calls = tool_calls

    choice = MagicMock()
    choice.delta = delta
    choice.finish_reason = finish_reason

    chunk.choices = [choice]
    return chunk


class TestLLMClientFinishReasons(unittest.TestCase):
    """Verify that non-'stop' finish reasons don't silently drop content."""

    def setUp(self):
        self.client = MagicMock()
        self.llm = LLMClient(client=self.client, default_model="test-model")

    def test_length_finish_reason_preserves_content(self):
        """When finish_reason is 'length' (max tokens), accumulated content
        should still be yielded as a normal text response."""
        chunks = [
            _make_chunk(content="Hello "),
            _make_chunk(content="world"),
            _make_chunk(content=None, finish_reason="length"),
        ]

        self.client.chat.completions.create.return_value = chunks

        results = list(self.llm.chat_stream(
            messages=[{"role": "user", "content": "Hi"}],
            max_tokens=2,
        ))

        # Should have yielded "Hello " and "world" as text tokens
        text_parts = [r for r in results if isinstance(r, str)]
        self.assertEqual("".join(text_parts), "Hello world",
            f"BUG: Content lost on 'length' finish reason. Got: {results}")

    def test_content_filter_finish_reason_returns_empty(self):
        """When finish_reason is 'content_filter' (safety) with no prior
        content, the stream should end gracefully (empty accumulated).
        The orchestrator will handle the empty response."""
        chunks = [
            _make_chunk(content=None, finish_reason="content_filter"),
        ]

        self.client.chat.completions.create.return_value = chunks

        results = list(self.llm.chat_stream(
            messages=[{"role": "user", "content": "Bad prompt"}],
            max_tokens=200,
        ))

        # No text should be yielded
        text_parts = [r for r in results if isinstance(r, str)]
        self.assertEqual(text_parts, [],
            f"Expected no content on content_filter, got: {text_parts}")

    def test_content_filter_with_partial_content(self):
        """If content was partially generated before the content filter
        kicked in, that partial content should be preserved."""
        chunks = [
            _make_chunk(content="I think "),
            _make_chunk(content=None, finish_reason="content_filter"),
        ]

        self.client.chat.completions.create.return_value = chunks

        results = list(self.llm.chat_stream(
            messages=[{"role": "user", "content": "Questionable"}],
            max_tokens=200,
        ))

        text_parts = [r for r in results if isinstance(r, str)]
        self.assertIn("I think", "".join(text_parts),
            f"BUG: Partial content lost on content_filter. Got: {results}")


if __name__ == "__main__":
    unittest.main()
