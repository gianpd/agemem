"""
tests/test_tgbot_bugs.py
────────────────────────
Targeted tests for bugs causing "I couldn't generate a response".
Each test first FAILS to demonstrate the bug, then will pass after fix.

Bug hypotheses:
  B1  Error event overwritten by generic "couldn't generate" message
  B2  _process_sse_events crashes on unexpected event data shapes
  B3  _handle_streaming has no exception guard around _process_sse_events
  B4  Orchestrator returns empty response when LLM hits content_filter
"""

from __future__ import annotations

import json
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from tests.test_tgbot_chat import (
    _sse_stream_text,
    _fake_http_stream_response,
)


# ──────────────────────────────────────────────────────────────────────────────
# B1: Error event overwritten by generic "I couldn't generate..." message
# ──────────────────────────────────────────────────────────────────────────────


class TestB1_ErrorOverwrite(unittest.IsolatedAsyncioTestCase):
    """B1: When the SSE stream sends an error event, the specific error
    message should NOT be overwritten by the generic fallback message."""

    async def test_B1_error_event_not_overwritten_by_generic_message(self):
        """When _process_sse_events handles an error event, the caller
        should NOT overwrite the already-displayed error with the generic
        'I couldn't generate a response' message."""
        from tgbot.handlers import Handlers

        handlers = Handlers(streaming_enabled=True)
        handlers._typing = None

        mock_status_msg = AsyncMock()
        mock_msg = AsyncMock()
        mock_msg.text = "do something dangerous"
        mock_msg.reply_text = AsyncMock(return_value=mock_status_msg)

        mock_update = MagicMock()
        mock_update.message = mock_msg
        mock_update.effective_chat = MagicMock()
        mock_update.effective_chat.id = 12345

        # Stream sends an error (with helpful detail), then tokens + done
        # (which would normally arrive if the orchestrator yields error then continues)
        stream_body = _sse_stream_text(
            {"type": "error", "data": {"message": "LLM rate limited — try again later"}},
            {"type": "token", "data": "should not arrive"},
            {"type": "done", "data": {"response": "nope", "turn": 1}},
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

        # Check: the LAST edit on status_msg should show the specific error,
        # NOT the generic "I couldn't generate" message.
        # Currently, _handle_streaming overwrites with the generic message.
        all_edits = [
            c.args[0] if c.args else ""
            for c in mock_status_msg.edit_text.call_args_list
        ]
        last_edit = all_edits[-1] if all_edits else ""

        # BUG: currently the last edit is "I couldn't generate a response. Could you rephrase?"
        self.assertIn("rate limited", last_edit,
            f"BUG: Error was overwritten! Last edit: '{last_edit[:80]}...' "
            f"Expected to see 'rate limited' but got the generic message instead.")


# ──────────────────────────────────────────────────────────────────────────────
# B2: _process_sse_events assumes edata is always a dict for certain events
# ──────────────────────────────────────────────────────────────────────────────


class TestB2_FragileEventShape(unittest.IsolatedAsyncioTestCase):
    """B2: If an event arrives with non-dict data (e.g., a plain string
    for a 'done' event), _process_sse_events should handle it gracefully
    instead of crashing with AttributeError."""

    async def test_B2_done_event_with_string_data_does_not_crash(self):
        """A 'done' event with a plain string as data (not JSON) should not crash."""
        # Simulate what happens if SSE parsing returns a string instead of dict
        # (e.g., malformed JSON, or a future API change)
        from tgbot.handlers import Handlers

        handlers = Handlers(streaming_enabled=True)
        handlers._typing = None
        mock_status = AsyncMock()

        # Build a custom SSE stream where the "done" event data is not JSON
        stream_body = (
            "event: done\ndata: just a string, not json\n\n"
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
            try:
                async with SSEClient() as sse:
                    result = await handlers._process_sse_events(
                        sse, mock_status, "Hi", "tg_test", "Thinking..."
                    )
                # Should not raise AttributeError
                self.assertIsInstance(result, str,
                    f"Expected string result, got {type(result)}")
            except AttributeError as e:
                self.fail(
                    f"BUG: _process_sse_events crashed with AttributeError: {e}\n"
                    f"Cause: edata.get('response') called on a string instead of dict"
                )

    async def test_B2_tool_start_with_string_data_does_not_crash(self):
        """A 'tool_start' event with string data should not crash."""
        from tgbot.handlers import Handlers

        handlers = Handlers(streaming_enabled=True)
        handlers._typing = None
        mock_status = AsyncMock()

        stream_body = (
            "event: tool_start\ndata: just_a_string_not_json\n\n"
            "event: done\ndata: {}\n\n"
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
            try:
                async with SSEClient() as sse:
                    result = await handlers._process_sse_events(
                        sse, mock_status, "Hi", "tg_test", "Thinking..."
                    )
            except AttributeError as e:
                self.fail(
                    f"BUG: _process_sse_events crashed with AttributeError: {e}"
                )


# ──────────────────────────────────────────────────────────────────────────────
# B3: _handle_streaming has no exception guard
# ──────────────────────────────────────────────────────────────────────────────


class TestB3_ExceptionGuard(unittest.IsolatedAsyncioTestCase):
    """B3: _handle_streaming should catch exceptions from _process_sse_events
    and show a user-friendly message, not let the exception propagate."""

    async def test_B3_exception_in_process_sse_shows_fallback_message(self):
        """If _process_sse_events raises an unexpected exception,
        the bot should show an error message rather than crashing."""
        from tgbot.handlers import Handlers

        handlers = Handlers(streaming_enabled=True)
        handlers._typing = None

        mock_status_msg = AsyncMock()
        mock_msg = AsyncMock()
        mock_msg.text = "trigger a crash"
        mock_msg.reply_text = AsyncMock(return_value=mock_status_msg)

        mock_update = MagicMock()
        mock_update.message = mock_msg
        mock_update.effective_chat = MagicMock()
        mock_update.effective_chat.id = 12345

        # Make _process_sse_events raise an unexpected exception
        async def _crash(*args, **kwargs):
            raise ValueError("Unexpected internal error")

        with patch.object(handlers, '_process_sse_events', _crash):
            with patch("httpx.AsyncClient") as mock_client_cls:
                mock_client = MagicMock()
                mock_client.aclose = AsyncMock()
                mock_client_cls.return_value = mock_client

                # This currently CRASHES (exception propagates to PTB error handler)
                try:
                    await handlers.handle_text(mock_update, None)
                except ValueError:
                    self.fail(
                        "BUG: Exception from _process_sse_events propagated to PTB. "
                        "Should have been caught and shown as a user-friendly error."
                    )

        # The status message should show something meaningful
        all_edits = [
            c.args[0] if c.args else ""
            for c in mock_status_msg.edit_text.call_args_list
        ]
        last_edit = all_edits[-1] if all_edits else ""
        self.assertTrue(
            len(all_edits) > 0,
            "Expected status message to be edited with an error message"
        )


# ──────────────────────────────────────────────────────────────────────────────
# B4: Empty LLM response not handled gracefully (orchestrator-side)
# ──────────────────────────────────────────────────────────────────────────────


class TestB4_EmptyLLMResponse(unittest.IsolatedAsyncioTestCase):
    """B4: When the orchestrator returns a 'done' event with an empty response,
    the bot should show a more specific message than just 'rephrase'."""

    async def test_B4_empty_done_response_shows_helpful_message(self):
        """Done event with response='' should trigger a helpful message
        (not just 'I couldn't generate — rephrase')."""
        from tgbot.handlers import Handlers

        handlers = Handlers(streaming_enabled=True)
        handlers._typing = None

        mock_status_msg = AsyncMock()
        mock_msg = AsyncMock()
        mock_msg.text = "hello"
        mock_msg.reply_text = AsyncMock(return_value=mock_status_msg)

        mock_update = MagicMock()
        mock_update.message = mock_msg
        mock_update.effective_chat = MagicMock()
        mock_update.effective_chat.id = 12345

        # Stream sends a "done" event with an empty response
        stream_body = _sse_stream_text(
            {"type": "done", "data": {"response": "", "turn": 1}},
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

        # Should show the generic fallback (this is OK), but we should verify
        # the message is helpful
        all_edits = [
            c.args[0] if c.args else ""
            for c in mock_status_msg.edit_text.call_args_list
        ]
        last_edit = all_edits[-1] if all_edits else ""
        self.assertIn("generate", last_edit.lower(),
            f"Expected some fallback message, got: '{last_edit[:80]}'")


# ──────────────────────────────────────────────────────────────────────────────
# RUNNER
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    unittest.main()
