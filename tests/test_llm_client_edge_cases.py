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

    def test_tool_call_deltas_in_earlier_chunks_finish_in_later_chunk(self):
        """B5: Tool call deltas arrive in earlier chunks, but the final chunk
        has finish_reason='tool_calls' with NO tool_calls delta. This is how
        some providers (OpenRouter with Qwen) stream tool calls.
        
        The finish_reason check for tool_call_acc must NOT be inside the
        `if tc_deltas:` block — it must fire on any chunk with finish_reason.
        """
        from agents.llm_client import ToolCallResponse

        # Helper to make a chunk with tool_call deltas
        def _make_tc_chunk(finish_reason=None, index=0, tc_id=None, name=None, arguments=None):
            chunk = MagicMock()
            chunk.usage = None
            delta = MagicMock()
            delta.content = None  # No text content during tool call generation
            tc = MagicMock()
            tc.index = index
            tc.id = tc_id
            tc.function = MagicMock()
            tc.function.name = name
            tc.function.arguments = arguments
            delta.tool_calls = [tc]
            choice = MagicMock()
            choice.delta = delta
            choice.finish_reason = finish_reason
            chunk.choices = [choice]
            return chunk

        chunks = [
            _make_tc_chunk(finish_reason=None, index=0, tc_id="call_1", name="web_"),
            _make_tc_chunk(finish_reason=None, index=0, name="search", arguments='{"query"'),
            _make_tc_chunk(finish_reason=None, index=0, arguments=': "hello"}'),
            # FINAL CHUNK: finish_reason=tool_calls but NO tc_deltas on delta
            _make_chunk(content="", finish_reason="tool_calls"),
        ]

        self.client.chat.completions.create.return_value = chunks

        results = list(self.llm.chat_stream(
            messages=[{"role": "user", "content": "search for hello"}],
            max_tokens=200,
            tools=[{"type": "function", "function": {"name": "web_search", "parameters": {}}}],
        ))

        # Must have yielded a ToolCallResponse
        tool_calls = [r for r in results if isinstance(r, ToolCallResponse)]
        self.assertEqual(len(tool_calls), 1,
            f"BUG B5: ToolCallResponse not yielded when finish_reason "
            f"arrived on chunk without tc_deltas. Got: {results}")
        self.assertEqual(tool_calls[0].tool_call.function.name, "web_search")
        self.assertEqual(tool_calls[0].tool_call.function.arguments, '{"query": "hello"}')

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
