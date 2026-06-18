"""Tests for the Telegram /ingest command and document upload handler."""

from __future__ import annotations

import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from tests.test_tgbot_chat import _sse_stream_text  # reuse if needed


def _make_update(filename: str, file_bytes: bytes, mime: str, caption=None):
    """Build a mock Telegram Update carrying a document message.

    reply_text is wired to return a trackable status message so handlers that
    edit-then-finalize (like handle_document) can be asserted on via edit_text.
    """
    update = MagicMock()
    msg = MagicMock()
    msg.document.file_id = "file_id_123"
    msg.document.file_name = filename
    msg.document.mime_type = mime
    msg.caption = caption
    msg.text = None
    status_msg = MagicMock()
    status_msg.edit_text = AsyncMock()
    msg.reply_text = AsyncMock(return_value=status_msg)
    msg.reply_document = AsyncMock()
    update.message = msg
    update.effective_chat = MagicMock()
    update.effective_chat.id = 12345
    update.effective_user = MagicMock()
    update.effective_user.id = 12345
    return update, file_bytes, status_msg


class TestIngestCommand(unittest.IsolatedAsyncioTestCase):
    async def test_ingest_command_without_document_shows_help(self):
        """/ingest with no attached document replies with usage instructions."""
        from tgbot.handlers import Handlers

        handlers = Handlers()
        update = MagicMock()
        update.message = MagicMock()
        update.message.document = None
        update.message.reply_text = AsyncMock()

        await handlers.ingest_help(update, None)

        update.message.reply_text.assert_awaited_once()
        text = update.message.reply_text.call_args[0][0]
        # Must mention supported types and how to use it
        self.assertIn(".pdf", text)
        self.assertIn(".docx", text)
        self.assertIn(".md", text)


class TestHandleDocument(unittest.IsolatedAsyncioTestCase):
    async def test_supported_document_uploads_and_reports_doc_id(self):
        """handle_document downloads the file and POSTs to /chat/corpus/upload."""
        from tgbot.handlers import Handlers

        handlers = Handlers(api_base="http://localhost:8010/api/v1")
        handlers._typing = None

        update, file_bytes, status_msg = _make_update(
            "spec.pdf", b"%PDF-1.4 test", "application/pdf"
        )

        # context.bot.get_file -> download_as_bytearray
        fake_file = MagicMock()
        fake_file.download_as_bytearray = AsyncMock(return_value=bytearray(file_bytes))
        context = MagicMock()
        context.bot.get_file = AsyncMock(return_value=fake_file)

        # Mock httpx: the handler uses self._get_client() -> shared client.post
        mock_post_resp = MagicMock()
        mock_post_resp.status_code = 200
        mock_post_resp.json.return_value = {
            "success": True,
            "doc_id": "abc123",
            "filename": "spec.pdf",
        }
        mock_post_resp.raise_for_status = MagicMock()

        with patch("httpx.AsyncClient") as mock_client_cls:
            mock_client = MagicMock()
            mock_client.aclose = AsyncMock()
            mock_client.post = AsyncMock(return_value=mock_post_resp)
            mock_client_cls.return_value = mock_client

            await handlers.handle_document(update, context)

        # Must have POSTed to the corpus upload endpoint with the user header
        self.assertTrue(mock_client.post.await_count >= 1)
        call = mock_client.post.await_args
        url = call.args[0]
        self.assertIn("/chat/corpus/upload", url)
        # Headers must carry the per-user id
        headers = call.kwargs.get("headers", {})
        self.assertEqual(headers.get("X-Agemem-User-ID"), "tg_12345")

        # Success result is edited onto the status message; must include doc_id
        self.assertTrue(status_msg.edit_text.await_count >= 1)
        edited = "\n".join(
            (c.args[0] if c.args else "")
            for c in status_msg.edit_text.await_args_list
        )
        self.assertIn("abc123", edited)

    async def test_unsupported_file_type_rejected_without_upload(self):
        """Unsupported types are rejected client-side; no upload is attempted."""
        from tgbot.handlers import Handlers

        handlers = Handlers()
        handlers._typing = None

        update, _, _ = _make_update("notes.txt", b"hi", "text/plain")
        fake_file = MagicMock()
        fake_file.download_as_bytearray = AsyncMock(return_value=bytearray(b"hi"))
        context = MagicMock()
        context.bot.get_file = AsyncMock(return_value=fake_file)

        with patch("httpx.AsyncClient") as mock_client_cls:
            mock_client = MagicMock()
            mock_client.post = AsyncMock()
            mock_client_cls.return_value = mock_client

            await handlers.handle_document(update, context)

        # No upload attempted
        self.assertEqual(mock_client.post.await_count, 0)
        # User told it's unsupported (via reply_text, not an edit)
        sent = update.message.reply_text.await_args[0][0]
        self.assertIn(".pdf", sent)

    async def test_server_error_surfaces_friendly_message(self):
        """If the API returns non-200, the user gets a friendly error (no crash)."""
        from tgbot.handlers import Handlers

        handlers = Handlers()
        handlers._typing = None

        update, file_bytes, status_msg = _make_update(
            "spec.pdf", b"%PDF-1.4 test", "application/pdf"
        )
        fake_file = MagicMock()
        fake_file.download_as_bytearray = AsyncMock(return_value=bytearray(file_bytes))
        context = MagicMock()
        context.bot.get_file = AsyncMock(return_value=fake_file)

        mock_post_resp = MagicMock()
        mock_post_resp.status_code = 500
        mock_post_resp.json.return_value = {"detail": "boom"}

        with patch("httpx.AsyncClient") as mock_client_cls:
            mock_client = MagicMock()
            mock_client.post = AsyncMock(return_value=mock_post_resp)
            mock_client_cls.return_value = mock_client

            await handlers.handle_document(update, context)

        # Failure message is edited onto the status message
        self.assertTrue(status_msg.edit_text.await_count >= 1)
        edited = status_msg.edit_text.await_args[0][0]
        # Friendly failure — must not leak a raw traceback
        self.assertTrue(
            "could not" in edited.lower() or "failed" in edited.lower() or "⚠️" in edited,
            f"Expected a friendly failure message, got: {edited}",
        )


if __name__ == "__main__":
    unittest.main()
