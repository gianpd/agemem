"""
tests/test_tgbot_chat.py
─────────────────────────
Unit tests for the Telegram bot chat interface.

Coverage
────────
PARSE
  T01  SSEClient._parse_sse_block – parses valid SSE event blocks
  T02  SSEClient._parse_sse_block – handles empty data
  T03  SSEClient._parse_sse_block – handles JSON-decode failures (plain string data)
  T04  SSEClient._parse_sse_block – ignores blocks with no event type

RECEIVE
  T05  SSEClient.stream – yields parsed events from a valid SSE stream
  T06  SSEClient.stream – yields tokens incrementally as they arrive
  T07  SSEClient.stream – yields error event on HTTP non-200
  T08  SSEClient.stream – yields error event on httpx.TimeoutException
  T09  SSEClient.stream – yields error event on httpx.ConnectError
  T10  SSEClient.stream – raises if used without context manager
  T11  SSEClient.stream – passes images in the request payload

SHOW (send messages to user)
  T12  Handlers._escape_md – escapes all special chars: _ * ` [ ]
  T13  Handlers._escape_md – passes clean text through unchanged
  T14  Handlers._safe_markdown_reply – sends with Markdown parse_mode
  T15  Handlers._safe_markdown_reply – falls back to plain text on exception
  T16  Handlers._safe_markdown_edit – edits with Markdown, falls back to plain text
  T17  split_long_message – short text returned as-is
  T18  split_long_message – splits at paragraph boundaries
  T19  split_long_message – splits at sentence boundaries
  T20  split_long_message – handles code-fence balancing across chunks
  T21  split_long_message – hard-splits when no boundary found
  T22  tg_user_id – maps Telegram chat_id to prefixed user_id

END-TO-END (combined parse+receive+show)
  T23  handle_text streaming – accumulates tokens, edits status, finalises
  T24  handle_text streaming – tool_start / tool_result updating
  T25  handle_text streaming – error event displayed and stream aborted
  T26  handle_text synchronous – fallback path on /chat endpoint
  T27  handle_text synchronous – handles httpx.ConnectError gracefully
  T28  handle_text synchronous – handles server non-200 gracefully
"""

from __future__ import annotations

import asyncio
import json
import unittest
from unittest.mock import AsyncMock, MagicMock, Mock, patch


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────


def _sse_event_block(event_type: str, data: dict | str | None) -> str:
    """Build a single SSE event block."""
    if data is None:
        return f"event: {event_type}\ndata:\n"
    if isinstance(data, str):
        return f"event: {event_type}\ndata: {data}\n"
    return f"event: {event_type}\ndata: {json.dumps(data)}\n"


def _sse_stream_text(*events: dict) -> str:
    """Build a full SSE stream as a raw text string (double-newline separated)."""
    parts = []
    for ev in events:
        block = _sse_event_block(ev["type"], ev.get("data"))
        parts.append(block)
    return "\n".join(parts) + "\n"


def _fake_http_stream_response(status_code: int, body_chunks: list[str]):
    """Build a mock httpx response for use with stream()."""
    resp = MagicMock()
    resp.status_code = status_code

    if status_code != 200:
        async def _read():
            return "".join(body_chunks).encode()
        resp.aread = _read
        resp.aiter_text = _return_empty_async_gen
    else:
        async def _build_aiter():
            for chunk in body_chunks:
                yield chunk
        resp.aiter_text = _build_aiter

    return resp


async def _return_empty_async_gen():
    """Async generator that yields nothing."""
    # This is used as a placeholder.
    if False:
        yield


# ──────────────────────────────────────────────────────────────────────────────
# TESTS — PARSE
# ──────────────────────────────────────────────────────────────────────────────


class TestSSEParse(unittest.TestCase):
    """T01–T04: Verify SSE event block parsing."""

    def test_T01_parses_valid_event_block(self):
        """SSEClient._parse_sse_block correctly parses a well-formed SSE block."""
        from tgbot.streaming import SSEClient

        block = _sse_event_block("token", "Hello")
        result = SSEClient._parse_sse_block(block.strip())

        self.assertIsNotNone(result)
        self.assertEqual(result["type"], "token")
        self.assertEqual(result["data"], "Hello")

    def test_T01_parses_json_data(self):
        """SSEClient._parse_sse_block decodes JSON data payloads."""
        from tgbot.streaming import SSEClient

        payload = {"name": "web_search", "success": True}
        block = _sse_event_block("tool_result", payload)
        result = SSEClient._parse_sse_block(block.strip())

        self.assertIsNotNone(result)
        self.assertEqual(result["type"], "tool_result")
        self.assertEqual(result["data"], payload)

    def test_T02_handles_empty_data(self):
        """T02: Empty data line yields data=None."""
        from tgbot.streaming import SSEClient

        block = "event: thought\ndata:\n"
        result = SSEClient._parse_sse_block(block)

        self.assertIsNotNone(result)
        self.assertEqual(result["type"], "thought")
        self.assertIsNone(result["data"])

    def test_T03_handles_json_decode_failure(self):
        """T03: When data is not valid JSON, it is returned as plain string."""
        from tgbot.streaming import SSEClient

        block = "event: token\ndata: just some raw text\n"
        result = SSEClient._parse_sse_block(block)

        self.assertIsNotNone(result)
        self.assertEqual(result["type"], "token")
        self.assertEqual(result["data"], "just some raw text")

    def test_T04_ignores_blocks_with_no_event_type(self):
        """T04: Blocks without an event: line are silently skipped."""
        from tgbot.streaming import SSEClient

        block = "data: some garbage\n"
        result = SSEClient._parse_sse_block(block)

        self.assertIsNone(result)


# ──────────────────────────────────────────────────────────────────────────────
# TESTS — RECEIVE
# ──────────────────────────────────────────────────────────────────────────────


class TestSSEReceive(unittest.IsolatedAsyncioTestCase):
    """T05–T11: Verify SSE stream consumption and error handling."""

    @staticmethod
    def _build_stream_ctx_mock(resp):
        """Build a mock async context manager for httpx.AsyncClient.stream()."""
        ctx = MagicMock()
        ctx.__aenter__ = AsyncMock(return_value=resp)
        ctx.__aexit__ = AsyncMock(return_value=None)
        return ctx

    async def test_T05_yields_parsed_events(self):
        """T05: stream() yields properly typed events from a valid SSE stream."""
        from tgbot.streaming import SSEClient

        stream_body = _sse_stream_text(
            {"type": "token", "data": "Hello"},
            {"type": "token", "data": " world"},
            {"type": "done", "data": {"response": "Hello world", "turn": 1}},
        )

        with patch("httpx.AsyncClient") as mock_client_cls:
            mock_client = MagicMock()
            mock_client.aclose = AsyncMock()
            # stream() is sync, returns an async context manager
            mock_client.stream = MagicMock(
                return_value=self._build_stream_ctx_mock(
                    _fake_http_stream_response(200, [stream_body])
                )
            )
            mock_client_cls.return_value = mock_client

            events = []
            async with SSEClient(api_base="http://localhost:8010/api/v1") as sse:
                async for ev in sse.stream("Hello", user_id="tg_123"):
                    events.append(ev)

        self.assertEqual(len(events), 3)
        self.assertEqual(events[0], {"type": "token", "data": "Hello"})
        self.assertEqual(events[1], {"type": "token", "data": " world"})
        self.assertEqual(events[2]["type"], "done")
        self.assertEqual(events[2]["data"]["response"], "Hello world")

    async def test_T06_yields_tokens_incrementally(self):
        """T06: tokens arriving across chunk boundaries are correctly reassembled."""
        from tgbot.streaming import SSEClient

        # Simulate SSE stream split across chunk boundaries.
        # The SSEClient buffer accumulates partial blocks and emits them
        # once "\n\n" is seen. We must ensure the final block ends with "\n\n".
        chunk1 = "event: token\ndata: Hello"
        chunk2 = " world\n\n"
        chunk3 = "event: done\ndata: {}\n\n"

        with patch("httpx.AsyncClient") as mock_client_cls:
            mock_client = MagicMock()
            mock_client.aclose = AsyncMock()
            mock_client.stream = MagicMock(
                return_value=self._build_stream_ctx_mock(
                    _fake_http_stream_response(200, [chunk1, chunk2, chunk3])
                )
            )
            mock_client_cls.return_value = mock_client

            events = []
            async with SSEClient() as sse:
                async for ev in sse.stream("Hi", user_id="tg_123"):
                    events.append(ev)

        self.assertEqual(len(events), 2)
        self.assertEqual(events[0], {"type": "token", "data": "Hello world"})
        self.assertEqual(events[1], {"type": "done", "data": {}})

    async def test_T07_yields_error_on_http_non_200(self):
        """T07: stream() yields error event when SSE endpoint returns non-200."""
        from tgbot.streaming import SSEClient

        with patch("httpx.AsyncClient") as mock_client_cls:
            mock_client = MagicMock()
            mock_client.aclose = AsyncMock()
            mock_client.stream = MagicMock(
                return_value=self._build_stream_ctx_mock(
                    _fake_http_stream_response(500, ["Internal Server Error"])
                )
            )
            mock_client_cls.return_value = mock_client

            events = []
            async with SSEClient() as sse:
                async for ev in sse.stream("Hi", user_id="tg_123"):
                    events.append(ev)

        self.assertGreaterEqual(len(events), 1)
        self.assertEqual(events[0]["type"], "error")
        self.assertIn("500", events[0]["data"]["message"])

    async def test_T08_yields_error_on_timeout(self):
        """T08: stream() yields error event on httpx.TimeoutException."""
        import httpx
        from tgbot.streaming import SSEClient

        with patch("httpx.AsyncClient") as mock_client_cls:
            mock_client = MagicMock()
            mock_client.aclose = AsyncMock()
            # stream() is sync but raises inside the context manager's __aenter__
            ctx = MagicMock()
            ctx.__aenter__ = MagicMock(side_effect=httpx.TimeoutException("Request timed out"))
            mock_client.stream = MagicMock(return_value=ctx)
            mock_client_cls.return_value = mock_client

            events = []
            async with SSEClient() as sse:
                async for ev in sse.stream("Hi", user_id="tg_123"):
                    events.append(ev)

        self.assertGreaterEqual(len(events), 1)
        self.assertEqual(events[0]["type"], "error")
        self.assertIn("timed out", events[0]["data"]["message"].lower())

    async def test_T09_yields_error_on_connect_error(self):
        """T09: stream() yields error event on httpx.ConnectError."""
        import httpx
        from tgbot.streaming import SSEClient

        with patch("httpx.AsyncClient") as mock_client_cls:
            mock_client = MagicMock()
            mock_client.aclose = AsyncMock()
            ctx = MagicMock()
            ctx.__aenter__ = MagicMock(side_effect=httpx.ConnectError("Connection refused"))
            mock_client.stream = MagicMock(return_value=ctx)
            mock_client_cls.return_value = mock_client

            events = []
            async with SSEClient() as sse:
                async for ev in sse.stream("Hi", user_id="tg_123"):
                    events.append(ev)

        self.assertGreaterEqual(len(events), 1)
        self.assertEqual(events[0]["type"], "error")
        self.assertIn("not available", events[0]["data"]["message"].lower())

    async def test_T10_raises_if_used_without_context_manager(self):
        """T10: stream() raises RuntimeError if SSEClient used without ``async with``."""
        from tgbot.streaming import SSEClient

        sse = SSEClient()
        with self.assertRaises(RuntimeError) as ctx:
            async for _ in sse.stream("Hi", user_id="tg_123"):
                pass
        self.assertIn("context manager", str(ctx.exception))

    async def test_T11_passes_images_in_payload(self):
        """T11: stream() includes images in the request JSON payload."""
        from tgbot.streaming import SSEClient

        stream_body = _sse_stream_text(
            {"type": "done", "data": {"response": "Nice image!"}},
        )

        with patch("httpx.AsyncClient") as mock_client_cls:
            mock_client = MagicMock()
            mock_client.aclose = AsyncMock()
            captured_payload = {}

            def _capture_stream(method, url, json=None, headers=None, **kw):
                captured_payload["json"] = json
                captured_payload["headers"] = headers
                return self._build_stream_ctx_mock(
                    _fake_http_stream_response(200, [stream_body])
                )

            mock_client.stream = MagicMock(side_effect=_capture_stream)
            mock_client_cls.return_value = mock_client

            img_b64 = "aW1hZ2VkYXRh"
            async with SSEClient() as sse:
                async for _ in sse.stream(
                    "Describe", user_id="tg_42", images=[img_b64]
                ):
                    pass

        self.assertEqual(captured_payload["json"]["message"], "Describe")
        self.assertEqual(captured_payload["json"]["images"], [img_b64])
        self.assertEqual(captured_payload["headers"]["X-Agemem-User-ID"], "tg_42")


# ──────────────────────────────────────────────────────────────────────────────
# TESTS — SHOW (send messages to the user)
# ──────────────────────────────────────────────────────────────────────────────


class TestEscapeMarkdown(unittest.TestCase):
    """T12–T13: Markdown escaping for safe Telegram message display."""

    def test_T12_escapes_all_special_chars(self):
        """T12: _escape_md escapes *, _, `, [, ]."""
        from tgbot.handlers import Handlers

        text = "Hello *world* with _underscore_ and `code` and [link]"
        escaped = Handlers._escape_md(text)

        self.assertEqual(
            escaped,
            r"Hello \*world\* with \_underscore\_ and \`code\` and \[link\]",
        )

    def test_T12_escapes_mixed_special_chars(self):
        """T12: multiple occurrences of each special char are all escaped."""
        from tgbot.handlers import Handlers

        text = "a*b_c[d]e`f"
        escaped = Handlers._escape_md(text)
        self.assertEqual(escaped, r"a\*b\_c\[d\]e\`f")

    def test_T13_passes_clean_text_through(self):
        """T13: Text with no special markdown chars is returned unchanged."""
        from tgbot.handlers import Handlers

        text = "Just some plain text without any special chars at all."
        escaped = Handlers._escape_md(text)
        self.assertEqual(escaped, text)


class TestSafeMarkdownReply(unittest.IsolatedAsyncioTestCase):
    """T14–T15: Safe Markdown message sending with fallback."""

    async def test_T14_sends_with_markdown(self):
        """T14: _safe_markdown_reply calls reply_text with parse_mode='Markdown'."""
        from tgbot.handlers import Handlers

        mock_msg = AsyncMock()
        mock_update = MagicMock()
        mock_update.message = mock_msg

        await Handlers._safe_markdown_reply(mock_update, "Hello **bold**")

        mock_msg.reply_text.assert_called_once_with(
            "Hello **bold**", parse_mode="Markdown"
        )

    async def test_T15_falls_back_to_plain_text(self):
        """T15: If Markdown parse fails, falls back to plain-text reply_text."""
        from tgbot.handlers import Handlers

        mock_msg = AsyncMock()
        # First call raises, second succeeds
        mock_msg.reply_text.side_effect = [
            Exception("Bad Markdown"),
            None,
        ]
        mock_update = MagicMock()
        mock_update.message = mock_msg

        await Handlers._safe_markdown_reply(mock_update, "broken [markdown")

        self.assertEqual(mock_msg.reply_text.call_count, 2)
        # Second call should have no parse_mode
        self.assertNotIn(
            "parse_mode", mock_msg.reply_text.call_args_list[1].kwargs
        )


class TestSafeMarkdownEdit(unittest.IsolatedAsyncioTestCase):
    """T16: Safe Markdown message editing."""

    async def test_T16_edits_with_markdown_fallback(self):
        """T16: _safe_markdown_edit tries Markdown first, then plain text."""
        from tgbot.handlers import Handlers

        mock_status = AsyncMock()
        mock_status.edit_text.side_effect = [
            Exception("Markdown parse error"),
            None,
        ]

        await Handlers._safe_markdown_edit(mock_status, "some **text**")

        self.assertEqual(mock_status.edit_text.call_count, 2)
        self.assertEqual(
            mock_status.edit_text.call_args_list[0].kwargs["parse_mode"],
            "Markdown",
        )
        self.assertNotIn(
            "parse_mode", mock_status.edit_text.call_args_list[1].kwargs
        )

    async def test_T16_truncates_to_4090(self):
        """T16: Text is truncated to 4090 chars before editing."""
        from tgbot.handlers import Handlers

        mock_status = AsyncMock()
        long_text = "x" * 5000

        await Handlers._safe_markdown_edit(mock_status, long_text)

        sent = mock_status.edit_text.call_args[0][0]
        self.assertLessEqual(len(sent), 4090)


class TestSplitLongMessage(unittest.TestCase):
    """T17–T21: Message splitting for Telegram's 4096-char limit."""

    def test_T17_short_text_returned_as_is(self):
        """T17: Text under max_len is unchanged."""
        from tgbot.streaming import split_long_message

        text = "Short message"
        result = split_long_message(text)
        self.assertEqual(result, ["Short message"])

    def test_T17_exact_max_len(self):
        """T17: Text equal to max_len is returned in one chunk."""
        from tgbot.streaming import split_long_message

        text = "A" * 4096
        result = split_long_message(text, max_len=4096)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0], text)

    def test_T18_splits_at_paragraph_boundary(self):
        """T18: Prefers splitting at double-newline (paragraph break)."""
        from tgbot.streaming import split_long_message

        para1 = "First paragraph.\n" * 40
        para2 = "Second paragraph.\n" * 40
        text = para1 + "\n\n" + para2

        result = split_long_message(text, max_len=650)

        self.assertGreaterEqual(len(result), 2)
        for chunk in result:
            self.assertLessEqual(len(chunk), 650)

    def test_T19_splits_at_sentence_boundary(self):
        """T19: Falls back to sentence-ending punctuation when no paragraph break."""
        from tgbot.streaming import split_long_message

        text = ("This is sentence one. This is sentence two. " * 40).strip()

        result = split_long_message(text, max_len=500)

        self.assertGreaterEqual(len(result), 2)
        for chunk in result:
            self.assertLessEqual(len(chunk), 500)

    def test_T20_balances_code_fences(self):
        """T20: Code blocks that span splits are closed with ``` and reopened."""
        from tgbot.streaming import split_long_message

        # Build text where a code block straddles the split point.
        # ~4100 chars of prefix, then the code block, then suffix.
        prefix = "x" * 4100
        code_block = "\n```\ncode line 1\ncode line 2\ncode line 3\n"
        suffix = "\nplain text after code block"
        text = prefix + code_block + suffix

        # max_len chosen to split *inside* the code block
        result = split_long_message(text, max_len=4150)

        self.assertGreaterEqual(len(result), 2)
        # The first chunk must close its code fence
        self.assertTrue(result[0].rstrip().endswith("```"),
                        f"First chunk should end with ```, got: ...{result[0][-50:]}")
        # The second chunk must open a code fence
        self.assertTrue(result[1].lstrip().startswith("```"),
                        f"Second chunk should start with ```, got: {result[1][:50]}...")

    def test_T21_hard_splits_when_no_boundary_found(self):
        """T21: When no whitespace boundary exists, force-splits near max_len."""
        from tgbot.streaming import split_long_message

        text = "x" * 5000  # no spaces, no newlines, no punctuation
        result = split_long_message(text, max_len=1000)

        self.assertGreaterEqual(len(result), 2)
        # Combined should equal original
        self.assertEqual("".join(result), text)
        # The split_long_message uses a +1 offset on the split point
        # (to preserve the boundary character in normal cases).
        # For hard splits this means chunks can be up to max_len+1.
        for chunk in result:
            self.assertLessEqual(len(chunk), 1001,
                                f"Chunk length {len(chunk)} exceeds max_len+1")


class TestUserIDMapping(unittest.TestCase):
    """T22: Chat ID to user ID mapping."""

    def test_T22_maps_chat_id_to_prefixed_user_id(self):
        """T22: tg_user_id returns 'tg_{chat_id}'."""
        from tgbot.handlers import tg_user_id

        self.assertEqual(tg_user_id(12345), "tg_12345")
        self.assertEqual(tg_user_id(0), "tg_0")
        self.assertEqual(tg_user_id(-1001234567890), "tg_-1001234567890")


# ──────────────────────────────────────────────────────────────────────────────
# TESTS — END-TO-END (combined parse + receive + show)
# ──────────────────────────────────────────────────────────────────────────────


class TestHandleTextStreaming(unittest.IsolatedAsyncioTestCase):
    """T23–T28: End-to-end text handling with SSE streaming and sync fallback."""

    async def test_T23_accumulates_tokens_edits_status_finalises(self):
        """T23: Streaming flow — tokens accumulate, status edited, finalised."""
        from tgbot.handlers import Handlers

        handlers = Handlers(streaming_enabled=True)
        handlers._typing = None  # bypass typing indicator

        mock_status_msg = AsyncMock()
        mock_msg = AsyncMock()
        mock_msg.text = "Hello there"
        mock_msg.reply_text = AsyncMock(return_value=mock_status_msg)

        mock_update = MagicMock()
        mock_update.message = mock_msg
        mock_update.effective_chat = MagicMock()
        mock_update.effective_chat.id = 12345

        # Send enough tokens to exceed the 300-char debounce threshold
        # so that edit_text is actually called during streaming.
        big_token = "x" * 350  # triggers the len(accumulated) >= 300 branch
        final_response = big_token + " done"
        stream_body = _sse_stream_text(
            {"type": "token", "data": big_token},
            {"type": "token", "data": " done"},
            {"type": "done", "data": {"response": final_response, "turn": 1}},
        )

        with patch("httpx.AsyncClient") as mock_client_cls:
            mock_client = MagicMock()
            mock_client.aclose = AsyncMock()
            ctx = MagicMock()
            resp = _fake_http_stream_response(200, [stream_body])
            ctx.__aenter__ = AsyncMock(return_value=resp)
            ctx.__aexit__ = AsyncMock(return_value=None)
            mock_client.stream = MagicMock(return_value=ctx)
            mock_client_cls.return_value = mock_client

            await handlers.handle_text(mock_update, None)

        # Initial "Thinking..." placeholder was sent
        mock_msg.reply_text.assert_any_call("💭 Thinking...")

        # Status message was edited (at minimum, the final response edit)
        self.assertTrue(mock_status_msg.edit_text.called,
                        "Status message should have been edited during streaming")

        # At least one edit should contain the final response content
        all_edit_texts = [
            c.args[0] if c.args else ""
            for c in mock_status_msg.edit_text.call_args_list
        ]
        self.assertTrue(
            any(final_response in t for t in all_edit_texts),
            f"Final response '{final_response[:50]}...' not found in edits",
        )

    async def test_T24_tool_start_and_result_updating(self):
        """T24: tool_start and tool_result events update the status message."""
        from tgbot.handlers import Handlers

        handlers = Handlers(streaming_enabled=True)
        handlers._typing = None

        mock_status_msg = AsyncMock()
        mock_msg = AsyncMock()
        mock_msg.text = "search for cats"
        mock_msg.reply_text = AsyncMock(return_value=mock_status_msg)

        mock_update = MagicMock()
        mock_update.message = mock_msg
        mock_update.effective_chat = MagicMock()
        mock_update.effective_chat.id = 12345

        stream_body = _sse_stream_text(
            {"type": "tool_start", "data": {"name": "mcp__uwot__search_web"}},
            {"type": "tool_result", "data": {"name": "web_search", "success": True}},
            {"type": "token", "data": "Cats are great"},
            {"type": "done", "data": {"response": "Cats are great", "turn": 2}},
        )

        with patch("httpx.AsyncClient") as mock_client_cls:
            mock_client = MagicMock()
            mock_client.aclose = AsyncMock()
            ctx = MagicMock()
            resp = _fake_http_stream_response(200, [stream_body])
            ctx.__aenter__ = AsyncMock(return_value=resp)
            ctx.__aexit__ = AsyncMock(return_value=None)
            mock_client.stream = MagicMock(return_value=ctx)
            mock_client_cls.return_value = mock_client

            await handlers.handle_text(mock_update, None)

        all_edits = [
            c.args[0] if c.args else ""
            for c in mock_status_msg.edit_text.call_args_list
        ]
        self.assertTrue(
            any("web_search" in e for e in all_edits),
            f"Tool name 'web_search' not found in edits: {all_edits}",
        )

    async def test_T25_error_event_aborts_stream(self):
        """T25: When error event arrives, stream stops and error is shown."""
        from tgbot.handlers import Handlers

        handlers = Handlers(streaming_enabled=True)
        handlers._typing = None

        mock_status_msg = AsyncMock()
        mock_msg = AsyncMock()
        mock_msg.text = "crash"
        mock_msg.reply_text = AsyncMock(return_value=mock_status_msg)

        mock_update = MagicMock()
        mock_update.message = mock_msg
        mock_update.effective_chat = MagicMock()
        mock_update.effective_chat.id = 12345

        stream_body = _sse_stream_text(
            {"type": "error", "data": {"message": "Something broke"}},
            {"type": "token", "data": "never arrives"},
            {"type": "done", "data": {"response": "nope"}},
        )

        with patch("httpx.AsyncClient") as mock_client_cls:
            mock_client = MagicMock()
            mock_client.aclose = AsyncMock()
            ctx = MagicMock()
            resp = _fake_http_stream_response(200, [stream_body])
            ctx.__aenter__ = AsyncMock(return_value=resp)
            ctx.__aexit__ = AsyncMock(return_value=None)
            mock_client.stream = MagicMock(return_value=ctx)
            mock_client_cls.return_value = mock_client

            await handlers.handle_text(mock_update, None)

        all_edits = [
            c.args[0] if c.args else ""
            for c in mock_status_msg.edit_text.call_args_list
        ]
        self.assertTrue(
            any("Something broke" in e for e in all_edits),
            f"Error message not found in edits: {all_edits}",
        )

    async def test_T26_synchronous_fallback_path(self):
        """T26: Non-streaming path sends POST to /chat and replies with response."""
        from tgbot.handlers import Handlers

        handlers = Handlers(streaming_enabled=False)
        handlers._typing = None

        mock_msg = AsyncMock()
        mock_msg.text = "Sync please"
        mock_update = MagicMock()
        mock_update.message = mock_msg
        mock_update.effective_chat = MagicMock()
        mock_update.effective_chat.id = 12345

        fake_response = MagicMock()
        fake_response.status_code = 200
        fake_response.json.return_value = {"response": "Sync response", "turn": 1}
        fake_response.__aenter__ = AsyncMock(return_value=fake_response)
        fake_response.__aexit__ = AsyncMock(return_value=None)

        with patch("httpx.AsyncClient") as mock_client_cls:
            mock_client = MagicMock()
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=None)
            mock_client.post = MagicMock(return_value=fake_response)
            mock_client_cls.return_value = mock_client

            await handlers.handle_text(mock_update, None)

        # Should have POSTed to /chat with the message and user header
        mock_client.post.assert_called_once()
        call_kwargs = mock_client.post.call_args.kwargs
        self.assertEqual(call_kwargs["json"]["message"], "Sync please")
        self.assertIn("X-Agemem-User-ID", call_kwargs["headers"])

        # Response should be sent back to user
        mock_msg.reply_text.assert_called()

    async def test_T27_handles_connect_error_sync(self):
        """T27: Synchronous path shows user-friendly message on connection error."""
        import httpx
        from tgbot.handlers import Handlers

        handlers = Handlers(streaming_enabled=False)
        handlers._typing = None

        mock_msg = AsyncMock()
        mock_msg.text = "Are you there?"
        mock_update = MagicMock()
        mock_update.message = mock_msg
        mock_update.effective_chat = MagicMock()
        mock_update.effective_chat.id = 12345

        with patch("httpx.AsyncClient") as mock_client_cls:
            mock_client = MagicMock()
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=None)
            mock_client.post = MagicMock(
                side_effect=httpx.ConnectError("refused")
            )
            mock_client_cls.return_value = mock_client

            await handlers.handle_text(mock_update, None)

        reply_text = mock_msg.reply_text.call_args[0][0]
        self.assertIn("not available", reply_text.lower())

    async def test_T28_handles_server_error_sync(self):
        """T28: Synchronous path shows error status when server returns non-200."""
        from tgbot.handlers import Handlers

        handlers = Handlers(streaming_enabled=False)
        handlers._typing = None

        mock_msg = AsyncMock()
        mock_msg.text = "boom"
        mock_update = MagicMock()
        mock_update.message = mock_msg
        mock_update.effective_chat = MagicMock()
        mock_update.effective_chat.id = 12345

        fake_response = MagicMock()
        fake_response.status_code = 502

        with patch("httpx.AsyncClient") as mock_client_cls:
            mock_client = MagicMock()
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=None)
            # post() is async, returns the response directly (not awaited for ctx)
            mock_client.post = AsyncMock(return_value=fake_response)
            mock_client_cls.return_value = mock_client

            await handlers.handle_text(mock_update, None)

        reply_text = mock_msg.reply_text.call_args[0][0]
        self.assertIn("502", reply_text)


# ──────────────────────────────────────────────────────────────────────────────
# TESTS — SHOW: Command handlers produce correct output
# ──────────────────────────────────────────────────────────────────────────────


class TestCommandOutput(unittest.IsolatedAsyncioTestCase):
    """Verify command handlers render correct messages to the user."""

    @staticmethod
    def _make_async_client(get_response=None, post_response=None):
        """Build a mock httpx.AsyncClient that works as an async context manager."""
        client = MagicMock()
        client.__aenter__ = AsyncMock(return_value=client)
        client.__aexit__ = AsyncMock(return_value=None)
        if get_response is not None:
            client.get = AsyncMock(return_value=get_response)
        if post_response is not None:
            client.post = AsyncMock(return_value=post_response)
        return client

    @staticmethod
    def _make_json_resp(data: dict, status_code: int = 200):
        """Build a mock httpx response with .json()."""
        resp = MagicMock()
        resp.status_code = status_code
        resp.json.return_value = data
        return resp

    async def test_start_command_shows_welcome(self):
        """/start sends a welcome message with Markdown."""
        from tgbot.handlers import Handlers

        handlers = Handlers()
        mock_msg = AsyncMock()
        mock_update = MagicMock()
        mock_update.message = mock_msg

        await handlers.start(mock_update, None)

        call_args = mock_msg.reply_text.call_args
        self.assertIn("AgeMem", call_args[0][0])
        self.assertEqual(call_args.kwargs["parse_mode"], "Markdown")

    async def test_clear_command_calls_api(self):
        """/clear sends POST to /chat/clear with the user header."""
        from tgbot.handlers import Handlers

        handlers = Handlers(api_base="http://localhost:8010/api/v1")
        mock_msg = AsyncMock()
        mock_update = MagicMock()
        mock_update.message = mock_msg
        mock_update.effective_chat = MagicMock()
        mock_update.effective_chat.id = 111

        fake_resp = self._make_json_resp({})

        with patch("httpx.AsyncClient") as mock_client_cls:
            mock_client = self._make_async_client(post_response=fake_resp)
            mock_client_cls.return_value = mock_client

            await handlers.clear(mock_update, None)

        mock_client.post.assert_called_once()
        headers = mock_client.post.call_args.kwargs["headers"]
        self.assertEqual(headers["X-Agemem-User-ID"], "tg_111")

    async def test_forget_command_calls_api(self):
        """/forget sends POST to /chat/forget."""
        from tgbot.handlers import Handlers

        handlers = Handlers()
        mock_msg = AsyncMock()
        mock_update = MagicMock()
        mock_update.message = mock_msg
        mock_update.effective_chat = MagicMock()
        mock_update.effective_chat.id = 222

        fake_resp = self._make_json_resp({})

        with patch("httpx.AsyncClient") as mock_client_cls:
            mock_client = self._make_async_client(post_response=fake_resp)
            mock_client_cls.return_value = mock_client

            await handlers.forget(mock_update, None)

        mock_client.post.assert_called_once()
        headers = mock_client.post.call_args.kwargs["headers"]
        self.assertEqual(headers["X-Agemem-User-ID"], "tg_222")

    async def test_stats_command_shows_utilisation(self):
        """/stats renders utilisation, tokens, message count."""
        from tgbot.handlers import Handlers

        handlers = Handlers()
        mock_msg = AsyncMock()
        mock_update = MagicMock()
        mock_update.message = mock_msg
        mock_update.effective_chat = MagicMock()
        mock_update.effective_chat.id = 333

        api_data = {
            "utilisation": 0.65,
            "tokens": 5850,
            "messages": 14,
            "pinned": 2,
            "overflow_risk": False,
        }
        fake_resp = self._make_json_resp(api_data)

        with patch("httpx.AsyncClient") as mock_client_cls:
            mock_client = self._make_async_client(get_response=fake_resp)
            mock_client_cls.return_value = mock_client

            await handlers.stats(mock_update, None)

        sent = mock_msg.reply_text.call_args[0][0]
        self.assertIn("5850", sent)
        self.assertIn("14", sent)
        self.assertIn("65%", sent)

    async def test_memory_command_lists_entries(self):
        """/memory renders LTM entries with escaped markdown."""
        from tgbot.handlers import Handlers

        handlers = Handlers()
        mock_msg = AsyncMock()
        mock_update = MagicMock()
        mock_update.message = mock_msg
        mock_update.effective_chat = MagicMock()
        mock_update.effective_chat.id = 444

        api_data = {
            "total": 2,
            "entries": [
                {"content": "User likes *pizza*", "learning_score": 0.85},
                {"content": "User dislikes _broccoli_", "learning_score": 0.72},
            ],
        }
        fake_resp = self._make_json_resp(api_data)

        with patch("httpx.AsyncClient") as mock_client_cls:
            mock_client = self._make_async_client(get_response=fake_resp)
            mock_client_cls.return_value = mock_client

            await handlers.memory(mock_update, None)

        sent = mock_msg.reply_text.call_args[0][0]
        self.assertIn(r"\*pizza\*", sent)
        self.assertIn(r"\_broccoli\_", sent)
        self.assertIn("0.85", sent)
        self.assertIn("0.72", sent)

    async def test_memory_command_empty(self):
        """/memory shows empty state when total=0."""
        from tgbot.handlers import Handlers

        handlers = Handlers()
        mock_msg = AsyncMock()
        mock_update = MagicMock()
        mock_update.message = mock_msg
        mock_update.effective_chat = MagicMock()
        mock_update.effective_chat.id = 555

        api_data = {"total": 0, "entries": []}
        fake_resp = self._make_json_resp(api_data)

        with patch("httpx.AsyncClient") as mock_client_cls:
            mock_client = self._make_async_client(get_response=fake_resp)
            mock_client_cls.return_value = mock_client

            await handlers.memory(mock_update, None)

        sent = mock_msg.reply_text.call_args[0][0]
        self.assertTrue(
            "No long-term memories" in sent or "📭" in sent,
            f"Expected empty-state message, got: {sent}",
        )

    async def test_tools_command_lists_tools(self):
        """/tools renders tool names with escaped descriptions."""
        from tgbot.handlers import Handlers

        handlers = Handlers()
        mock_msg = AsyncMock()
        mock_update = MagicMock()
        mock_update.message = mock_msg
        mock_update.effective_chat = MagicMock()
        mock_update.effective_chat.id = 666

        api_data = {
            "tools": [
                {"name": "web_search", "description": "Search the [web] for info"},
                {"name": "read_file", "description": "Read a file with `path`"},
            ],
        }
        fake_resp = self._make_json_resp(api_data)

        with patch("httpx.AsyncClient") as mock_client_cls:
            mock_client = self._make_async_client(get_response=fake_resp)
            mock_client_cls.return_value = mock_client

            await handlers.tools(mock_update, None)

        sent = mock_msg.reply_text.call_args[0][0]
        self.assertIn(r"\[web\]", sent)
        self.assertIn(r"\`path\`", sent)


# ──────────────────────────────────────────────────────────────────────────────
# TESTS — NEW: SSE event processing (shared handler)
# ──────────────────────────────────────────────────────────────────────────────


class TestProcessSSEEvents(unittest.IsolatedAsyncioTestCase):
    """T29–T31: Verify the shared SSE event processor and commit logic."""

    async def test_T29_process_sse_done_without_tokens(self):
        """T29: done event without prior tokens returns accumulated text."""
        from tgbot.handlers import Handlers

        handlers = Handlers(streaming_enabled=True)
        handlers._typing = None
        mock_status = AsyncMock()

        # Build an SSE stream with only a done event (no tokens)
        done_data = {"type": "done", "data": {"response": "Short reply", "turn": 1}}
        stream_body = _sse_stream_text(done_data)

        with patch("httpx.AsyncClient") as mock_client_cls:
            mock_client = MagicMock()
            mock_client.aclose = AsyncMock()
            ctx = MagicMock()
            resp = _fake_http_stream_response(200, [stream_body])
            ctx.__aenter__ = AsyncMock(return_value=resp)
            ctx.__aexit__ = AsyncMock(return_value=None)
            mock_client.stream = MagicMock(return_value=ctx)
            mock_client_cls.return_value = mock_client

            from tgbot.streaming import SSEClient
            async with SSEClient() as sse:
                result = await handlers._process_sse_events(
                    sse, mock_status, "Hi", "tg_test", "Thinking..."
                )

        # Should return the response even though no tokens were streamed
        self.assertEqual(result, "Short reply")

    async def test_mcp_web_search_failure_surfaces_user_notice(self):
        """When the uwot MCP search tool fails, the status message must tell
        the user web search is unavailable — not the generic '❌ … completed'
        that hides the cause."""
        from tgbot.handlers import Handlers

        handlers = Handlers(streaming_enabled=True)
        handlers._typing = None
        mock_status = AsyncMock()

        stream_body = _sse_stream_text(
            {"type": "tool_start", "data": {"name": "mcp__uwot__search_web"}},
            {"type": "tool_result", "data": {"name": "mcp__uwot__search_web", "success": False}},
            {"type": "done", "data": {"response": "I answered from memory.", "turn": 1}},
        )

        with patch("httpx.AsyncClient") as mock_client_cls:
            mock_client = MagicMock()
            mock_client.aclose = AsyncMock()
            ctx = MagicMock()
            resp = _fake_http_stream_response(200, [stream_body])
            ctx.__aenter__ = AsyncMock(return_value=resp)
            ctx.__aexit__ = AsyncMock(return_value=None)
            mock_client.stream = MagicMock(return_value=ctx)
            mock_client_cls.return_value = mock_client

            from tgbot.streaming import SSEClient
            async with SSEClient() as sse:
                await handlers._process_sse_events(
                    sse, mock_status, "search the web", "tg_test", "Thinking..."
                )

        all_edits = [
            c.args[0] if c.args else ""
            for c in mock_status.edit_text.call_args_list
        ]
        # The user must see a clear web-search-unavailable notice, not a bare ❌
        self.assertTrue(
            any("web search" in e.lower() and "unavail" in e.lower() for e in all_edits),
            f"Expected a 'web search unavailable' notice, got edits: {all_edits}",
        )
        self.assertFalse(
            any(e.startswith("❌ mcp__uwot__search_web completed") for e in all_edits),
            "Should not show the generic '❌ … completed' for an MCP search failure",
        )

    async def test_other_tool_failure_keeps_generic_icon(self):
        """Non-web_search tool failures keep the existing generic ❌ behaviour
        (regression guard: only web_search is special-cased)."""
        from tgbot.handlers import Handlers

        handlers = Handlers(streaming_enabled=True)
        handlers._typing = None
        mock_status = AsyncMock()

        stream_body = _sse_stream_text(
            {"type": "tool_result", "data": {"name": "grep_corpus", "success": False}},
            {"type": "done", "data": {"response": "done", "turn": 1}},
        )

        with patch("httpx.AsyncClient") as mock_client_cls:
            mock_client = MagicMock()
            mock_client.aclose = AsyncMock()
            ctx = MagicMock()
            resp = _fake_http_stream_response(200, [stream_body])
            ctx.__aenter__ = AsyncMock(return_value=resp)
            ctx.__aexit__ = AsyncMock(return_value=None)
            mock_client.stream = MagicMock(return_value=ctx)
            mock_client_cls.return_value = mock_client

            from tgbot.streaming import SSEClient
            async with SSEClient() as sse:
                await handlers._process_sse_events(
                    sse, mock_status, "hi", "tg_test", "Thinking..."
                )

        all_edits = [
            c.args[0] if c.args else ""
            for c in mock_status.edit_text.call_args_list
        ]
        self.assertTrue(
            any(e.startswith("❌ grep_corpus completed") for e in all_edits),
            f"Generic ❌ behaviour expected for grep_corpus, got: {all_edits}",
        )

    async def test_T30_commit_response_short(self):
        """T30: Short response (≤4090) is edited into the status message."""
        from tgbot.handlers import Handlers

        handlers = Handlers()
        mock_status = AsyncMock()
        mock_update = MagicMock()

        short_text = "Hello world" * 10  # ~110 chars
        await handlers._commit_response(mock_update, mock_status, short_text)

        # Should have edited the status message, not sent new messages
        mock_status.edit_text.assert_called_once()
        self.assertIn(short_text, mock_status.edit_text.call_args[0][0])

    async def test_T31_commit_response_long_splits(self):
        """T31: Long response (>4090) is split with continuation hint."""
        from tgbot.handlers import Handlers

        handlers = Handlers()
        mock_status = AsyncMock()
        mock_msg = AsyncMock()
        mock_update = MagicMock()
        mock_update.message = mock_msg

        # Build text that exceeds 4090 chars
        long_text = ("This is a long paragraph. " * 180).strip()
        self.assertGreater(len(long_text), 4090)

        await handlers._commit_response(mock_update, mock_status, long_text)

        # Status message should show first part + continuation hint
        edit_call = mock_status.edit_text.call_args[0][0]
        self.assertIn("continued below", edit_call)
        self.assertLessEqual(len(edit_call), 4100)

        # Additional messages should be sent for remaining parts
        self.assertTrue(mock_msg.reply_text.called,
                        f"Expected reply_text for remaining chunks")


# ──────────────────────────────────────────────────────────────────────────────
# TESTS — NEW: Typing indicator timeout
# ──────────────────────────────────────────────────────────────────────────────


class TestTypingIndicatorTimeout(unittest.IsolatedAsyncioTestCase):
    """T32: TypingIndicator respects MAX_DURATION timeout."""

    async def test_T32_typing_indicator_stops_after_max_duration(self):
        """T32: _keep_typing exits the loop after MAX_DURATION seconds."""
        from tgbot.streaming import TypingIndicator

        # Shorten MAX_DURATION for testing
        TypingIndicator.MAX_DURATION = 0.1

        mock_app = MagicMock()
        mock_app.bot = AsyncMock()
        mock_app.bot.send_chat_action = AsyncMock()

        indicator = TypingIndicator(mock_app)
        # Run the _keep_typing loop — it should exit after ~0.1s
        await indicator._keep_typing(12345)

        # Should have called send_chat_action at least once, at most a few times
        self.assertGreaterEqual(mock_app.bot.send_chat_action.call_count, 1)
        self.assertLess(mock_app.bot.send_chat_action.call_count, 5,
                        f"Expected <5 calls, got {mock_app.bot.send_chat_action.call_count}")


# ──────────────────────────────────────────────────────────────────────────────
# TESTS — NEW: Access control middleware
# ──────────────────────────────────────────────────────────────────────────────


class TestAccessControl(unittest.IsolatedAsyncioTestCase):
    """T33: Unauthorized users are blocked."""

    async def test_T33_block_unauthorized_user(self):
        """T33: _block_unauthorized_user sends access-denied message."""
        from tgbot.bot import _block_unauthorized_user

        mock_msg = AsyncMock()
        mock_update = MagicMock()
        mock_update.message = mock_msg
        mock_user = MagicMock()
        mock_user.id = 99999
        mock_update.effective_user = mock_user

        await _block_unauthorized_user(mock_update, None)

        mock_msg.reply_text.assert_called_once()
        self.assertIn("Access denied", mock_msg.reply_text.call_args[0][0])


# ──────────────────────────────────────────────────────────────────────────────
# RUNNER
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    unittest.main()
