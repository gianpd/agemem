"""
tgbot/handlers.py
─────────────────
Telegram bot command and message handlers for AgeMem.

Each handler maps a Telegram command or message type to an AgeMem
API action. All handlers are async (python-telegram-bot v20+).
"""

from __future__ import annotations

import base64
import logging
import time
from typing import Optional

import httpx
from telegram import Update
from telegram.ext import ContextTypes

from tgbot.streaming import SSEClient, TypingIndicator, split_long_message

logger = logging.getLogger(__name__)


def tg_user_id(chat_id: int) -> str:
    """Map Telegram chat_id to AgeMem user_id for per-user isolation."""
    return f"tg_{chat_id}"


class Handlers:
    """
    Collection of Telegram update handlers wired to the AgeMem API.

    Parameters
    ----------
    api_base : str
        Base URL of the AgeMem REST API (e.g. ``http://localhost:8010/api/v1``).
    streaming_enabled : bool
        Whether to use SSE streaming for chat responses.
    """

    def __init__(
        self,
        api_base: str = "http://localhost:8010/api/v1",
        streaming_enabled: bool = True,
    ):
        self._api_base = api_base.rstrip("/")
        self._streaming_enabled = streaming_enabled
        self._typing: Optional[TypingIndicator] = None
        self._client: Optional[httpx.AsyncClient] = None

    async def _get_client(self) -> httpx.AsyncClient:
        """Get or create a shared httpx client with connection pooling."""
        if self._client is None:
            self._client = httpx.AsyncClient(
                timeout=httpx.Timeout(10.0),
                limits=httpx.Limits(
                    max_keepalive_connections=10,
                    max_connections=20,
                    keepalive_expiry=30.0,
                ),
            )
        return self._client

    async def close(self):
        """Close the shared httpx client."""
        if self._client:
            await self._client.aclose()
            self._client = None

    def set_typing_indicator(self, typing: TypingIndicator):
        """Wire the typing indicator (set during bot setup)."""
        self._typing = typing

    # ── Markdown helpers ─────────────────────────────────────────────────

    @staticmethod
    async def _safe_markdown_edit(status_msg, text: str):
        """Edit a message with Markdown parse mode, falling back to plain text."""
        try:
            await status_msg.edit_text(text[:4090], parse_mode="Markdown")
        except Exception:
            try:
                await status_msg.edit_text(text[:4090])
            except Exception:
                pass  # ignore if edit also fails (e.g. message deleted)

    @staticmethod
    def _safe_get(data, key: str, default=None):
        """Safely extract a value from event data.

        Handles the case where data is not a dict (e.g., raw string from
        failed JSON parse), avoiding AttributeError from .get() calls.
        """
        if isinstance(data, dict):
            return data.get(key, default)
        return default

    @staticmethod
    def _escape_md(text: str) -> str:
        """Escape Telegram Markdown special characters in variable content.

        Characters escaped: _ * ` [ ]
        This allows safe embedding of tool names, descriptions, and memory
        content into otherwise hand-crafted Markdown messages.
        """
        for ch in ("_", "*", "`", "[", "]"):
            text = text.replace(ch, f"\\{ch}")
        return text

    @staticmethod
    async def _safe_markdown_reply(update: Update, text: str):
        """Reply with Markdown parse mode, falling back to plain text."""
        try:
            await update.message.reply_text(text, parse_mode="Markdown")
        except Exception:
            try:
                await update.message.reply_text(text)
            except Exception:
                pass

    # ── Commands ──────────────────────────────────────────────────────────

    async def start(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle /start — welcome message."""
        await update.message.reply_text(
            "🤖 I'm **AgeMem**, an AI assistant with long-term memory.\n\n"
            "Just chat with me! I'll remember our conversations over time.\n\n"
            "**Commands:**\n"
            "/help — Show this help\n"
            "/clear — Reset short-term memory\n"
            "/forget — Wipe all memories\n"
            "/memory — List long-term memories\n"
            "/stats — Show memory stats\n"
            "/tools — List available tools\n"
            "/ingest — Add a document to your corpus",
            parse_mode="Markdown",
        )

    async def help_cmd(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle /help — show available commands."""
        await update.message.reply_text(
            "**AgeMem Commands**\n\n"
            "/start — Welcome message\n"
            "/help — This help text\n"
            "/clear — Clear short-term memory (keeps LTM)\n"
            "/forget — Wipe all long-term memories\n"
            "/memory — Show remembered facts (first 5)\n"
            "/stats — Memory usage statistics\n"
            "/tools — List available tools\n"
            "/ingest — Ingest a document (.pdf/.docx/.md) into your corpus\n\n"
            "Just send a message to chat. I'll stream responses live!",
            parse_mode="Markdown",
        )

    async def clear(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle /clear — reset STM."""
        uid = tg_user_id(update.effective_chat.id)
        try:
            client = await self._get_client()
            resp = await client.post(
                f"{self._api_base}/chat/clear",
                headers={"X-Agemem-User-ID": uid},
            )
            await update.message.reply_text(
                "🧹 Short-term memory cleared.\nI still remember our past conversations (LTM retained)."
            )
        except Exception:
            await update.message.reply_text("⚠️ Could not reach AgeMem server.")

    async def forget(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle /forget — wipe LTM."""
        uid = tg_user_id(update.effective_chat.id)
        try:
            client = await self._get_client()
            resp = await client.post(
                f"{self._api_base}/chat/forget",
                headers={"X-Agemem-User-ID": uid},
            )
            await update.message.reply_text(
                "🗑️ All memories erased. Starting fresh."
            )
        except Exception:
            await update.message.reply_text("⚠️ Could not reach AgeMem server.")

    async def memory(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle /memory — list LTM entries."""
        uid = tg_user_id(update.effective_chat.id)
        try:
            client = await self._get_client()
            resp = await client.get(
                f"{self._api_base}/chat/memory",
                headers={"X-Agemem-User-ID": uid},
            )
            data = resp.json()
        except Exception:
            await update.message.reply_text("⚠️ Could not reach AgeMem server.")
            return

        total = data.get("total", 0)
        entries = data.get("entries", [])
        if total == 0:
            await update.message.reply_text("📭 No long-term memories yet.")
            return

        lines = [f"🧠 **Long-term Memory** ({total} total)\n"]
        for i, entry in enumerate(entries[:5], 1):
            content = entry.get("content", "")
            score = entry.get("learning_score", 0)
            # Truncate per entry
            if len(content) > 200:
                content = content[:200] + "..."
            lines.append(f"{i}. `{score:.2f}` {Handlers._escape_md(content)}")

        if total > 5:
            lines.append(f"\n_... and {total - 5} more entries_")

        # Split if too long
        msg = "\n".join(lines)
        for chunk in split_long_message(msg):
            await Handlers._safe_markdown_reply(update, chunk)

    async def stats(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle /stats — show STM stats."""
        uid = tg_user_id(update.effective_chat.id)
        try:
            client = await self._get_client()
            resp = await client.get(
                f"{self._api_base}/chat/stats",
                headers={"X-Agemem-User-ID": uid},
            )
            data = resp.json()
        except Exception:
            await update.message.reply_text("⚠️ Could not reach AgeMem server.")
            return

        utilisation_pct = data.get("utilisation", 0) * 100
        emoji = "🟢" if utilisation_pct < 50 else "🟡" if utilisation_pct < 75 else "🔴"

        await update.message.reply_text(
            f"📊 **Memory Stats**\n\n"
            f"{emoji} STM: {data.get('tokens', 0)} tokens ({utilisation_pct:.0f}%)\n"
            f"💬 Messages: {data.get('messages', 0)}\n"
            f"📌 Pinned: {data.get('pinned', 0)}\n"
            f"⚠️ Overflow risk: {'Yes' if data.get('overflow_risk') else 'No'}",
            parse_mode="Markdown",
        )

    async def tools(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle /tools — list available tools."""
        uid = tg_user_id(update.effective_chat.id)
        try:
            client = await self._get_client()
            resp = await client.get(
                f"{self._api_base}/chat/tools",
                headers={"X-Agemem-User-ID": uid},
            )
            data = resp.json()
        except Exception:
            await update.message.reply_text("⚠️ Could not reach AgeMem server.")
            return

        tools_list = data.get("tools", [])
        if not tools_list:
            await update.message.reply_text("🔧 No tools available.")
            return

        lines = ["🔧 **Available Tools**\n"]
        for tool in tools_list:
            name = tool.get("name", "unknown")
            desc = tool.get("description", "")
            if len(desc) > 100:
                desc = desc[:100] + "..."
            lines.append(f"• **{Handlers._escape_md(name)}**: {Handlers._escape_md(desc)}")

        msg = "\n".join(lines)
        for chunk in split_long_message(msg):
            await Handlers._safe_markdown_reply(update, chunk)

    async def ingest_help(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle /ingest — show how to ingest a document into your corpus.

        If a document is attached to the command (caption = /ingest), it is
        ingested directly; otherwise usage instructions are shown.
        """
        if update.message and update.message.document:
            await self.handle_document(update, context)
            return

        await update.message.reply_text(
            "📥 **Ingest a document**\n\n"
            "Send me a file and I'll add it to your private corpus so I can "
            "search and read it in future conversations.\n\n"
            "**Supported types:** `.pdf`, `.docx`, `.md`\n\n"
            "Just attach the file (you can use `/ingest` as the caption).",
            parse_mode="Markdown",
        )

    # ── Message Handlers ──────────────────────────────────────────────────

    async def handle_text(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle incoming text messages — main chat flow."""
        if not update.message or not update.message.text:
            return

        chat_id = update.effective_chat.id
        text = update.message.text.strip()
        uid = tg_user_id(chat_id)

        # Start typing indicator
        if self._typing:
            self._typing.start(chat_id)

        try:
            if self._streaming_enabled:
                await self._handle_streaming(update, chat_id, text, uid)
            else:
                await self._handle_synchronous(update, chat_id, text, uid)
        finally:
            if self._typing:
                self._typing.stop(chat_id)

    async def handle_photo(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle incoming photo messages with optional captions."""
        if not update.message or not update.message.photo:
            return

        chat_id = update.effective_chat.id
        uid = tg_user_id(chat_id)

        # Download the highest-resolution version
        photo = update.message.photo[-1]
        try:
            file = await context.bot.get_file(photo.file_id)
            img_bytes = await file.download_as_bytearray()
            img_b64 = base64.b64encode(img_bytes).decode("utf-8")
        except Exception as exc:
            await update.message.reply_text(
                f"⚠️ Failed to download image: {exc}"
            )
            return

        caption = update.message.caption or "Describe this image"

        # Start typing indicator
        if self._typing:
            self._typing.start(chat_id)

        try:
            if self._streaming_enabled:
                status_msg = await update.message.reply_text("🖼️ Processing image...")
                last_status_text = "🖼️ Processing image..."
                final_response = None  # None = error already shown

                try:
                    async with SSEClient(self._api_base) as sse:
                        final_response = await self._process_sse_events(
                            sse, status_msg, caption, uid, last_status_text,
                            images=[img_b64]
                        )
                except Exception:
                    logger.exception("_process_sse_events crashed in photo handler")
                    await self._safe_markdown_edit(
                        status_msg, "⚠️ An internal error occurred. Please try again."
                    )
                    return

                if final_response is None:
                    # Error was already shown; don't overwrite
                    return
                if final_response:
                    await self._commit_response(update, status_msg, final_response)
                else:
                    await self._safe_markdown_edit(
                        status_msg, "I couldn't generate a response. Could you rephrase?"
                    )
            else:
                await self._handle_photo_sync(update, chat_id, uid, caption, img_b64)
        finally:
            if self._typing:
                self._typing.stop(chat_id)

    async def handle_document(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle incoming documents — ingest them into the user's corpus."""
        if not update.message or not update.message.document:
            return

        chat_id = update.effective_chat.id
        uid = tg_user_id(chat_id)
        document = update.message.document
        filename = document.file_name or "document"
        suffix = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""

        if suffix not in ("md", "pdf", "docx"):
            await update.message.reply_text(
                "⚠️ Unsupported file type. I can only ingest `.pdf`, `.docx`, or `.md` files."
            )
            return

        if self._typing:
            self._typing.start(chat_id)
        status_msg = await update.message.reply_text(
            f"📥 Ingesting `{Handlers._escape_md(filename)}`...", parse_mode="Markdown"
        )

        try:
            # Download the document bytes from Telegram
            try:
                tg_file = await context.bot.get_file(document.file_id)
                raw = await tg_file.download_as_bytearray()
            except Exception as exc:
                await Handlers._safe_markdown_edit(
                    status_msg, f"⚠️ Failed to download file: {exc}"
                )
                return

            # Upload to the user-scoped corpus endpoint
            try:
                client = await self._get_client()
                resp = await client.post(
                    f"{self._api_base}/chat/corpus/upload",
                    headers={"X-Agemem-User-ID": uid},
                    files={
                        "file": (filename, bytes(raw), document.mime_type or "application/octet-stream")
                    },
                    timeout=600.0,  # large PDFs can take a while to ingest
                )
            except Exception:
                await Handlers._safe_markdown_edit(
                    status_msg, "⚠️ Could not reach the AgeMem server."
                )
                return

            if resp.status_code != 200:
                detail = ""
                try:
                    detail = resp.json().get("detail", "")
                except Exception:
                    detail = resp.text[:300] if resp.text else ""
                msg = f"⚠️ Could not ingest `{Handlers._escape_md(filename)}`."
                if detail:
                    msg += f"\n\n{Handlers._escape_md(detail[:500])}"
                await Handlers._safe_markdown_edit(status_msg, msg)
                return

            data = resp.json()
            doc_id = data.get("doc_id") or "unknown"
            await Handlers._safe_markdown_edit(
                status_msg,
                f"✅ Ingested `{Handlers._escape_md(filename)}`\n"
                f"doc\\_id: `{Handlers._escape_md(doc_id)}`\n\n"
                "You can now ask me about this document.",
            )
        finally:
            if self._typing:
                self._typing.stop(chat_id)

    # ── Internal streaming handler ─────────────────────────────────────────

    async def _handle_streaming(
        self, update: Update, chat_id: int, text: str, uid: str
    ):
        """Process a text message through the SSE streaming endpoint."""
        # Send initial placeholder
        status_msg = await update.message.reply_text("💭 Thinking...")
        last_status_text = "💭 Thinking..."
        final_response = None  # None = error already shown; str = response text

        try:
            async with SSEClient(self._api_base) as sse:
                final_response = await self._process_sse_events(
                    sse, status_msg, text, uid, last_status_text
                )
        except Exception:
            logger.exception("_process_sse_events crashed")
            # Show a user-friendly error via the status message
            await self._safe_markdown_edit(
                status_msg, "⚠️ An internal error occurred. Please try again."
            )
            return

        # Finalize: commit the response
        if final_response is None:
            # Error was already shown by _process_sse_events
            return
        if final_response:
            await self._commit_response(update, status_msg, final_response)
        else:
            # Empty response from orchestrator (not an error)
            await self._safe_markdown_edit(
                status_msg, "I couldn't generate a response. Could you rephrase?"
            )

    # ── SSE event processor (shared by text and photo handlers) ───────────

    async def _process_sse_events(
        self,
        sse: "SSEClient",
        status_msg,
        message: str,
        uid: str,
        last_status_text: str,
        images: Optional[list[str]] = None,
    ) -> str | None:
        """
        Consume SSE events from the orchestrator, updating the status message.

        Returns:
            str  — final response text (may be empty if orchestrator produced none)
            None — an error was encountered and already displayed to the user
        """
        accumulated = ""
        last_edit = time.monotonic()
        # Throttle edits: min 600ms between edits to avoid rate limits
        MIN_EDIT_INTERVAL = 0.6
        # Only edit when at least this many new chars accumulated (reduces edits)
        MIN_CHAR_DELTA = 150
        last_edited_accumulated_len = 0
        response_text = ""

        async for event in sse.stream(message, uid, images=images):
            try:
                etype = event.get("type", "")
                edata = event.get("data")

                if etype == "thinking":
                    if last_status_text != "💭 Thinking...":
                        await status_msg.edit_text("💭 Thinking...")
                        last_status_text = "💭 Thinking..."
                        last_edited_accumulated_len = 0

                elif etype == "tool_start":
                    tool_name = self._safe_get(edata, "name", "tool")
                    new_text = f"🔧 Running {tool_name}..."
                    if last_status_text != new_text:
                        await status_msg.edit_text(new_text)
                        last_status_text = new_text

                elif etype == "tool_result":
                    tool_name = self._safe_get(edata, "name", "tool")
                    tool_success = self._safe_get(edata, "success", True)
                    if tool_name == "web_search" and not tool_success:
                        # UWOT search service unreachable / disabled: tell the user
                        # explicitly instead of the generic ❌ that hides the cause.
                        # The agent still has the error in its context and will answer
                        # from memory.
                        new_text = (
                            "⚠️ Web search unavailable — the search service may not "
                            "be running.\nI'll answer from memory instead."
                        )
                    else:
                        icon = "✅" if tool_success else "❌"
                        new_text = f"{icon} {tool_name} completed.\n\n{accumulated[:3800]}"
                    if last_status_text != new_text:
                        await status_msg.edit_text(new_text)
                        last_status_text = new_text

                elif etype == "token":
                    if edata is not None:
                        accumulated += str(edata)
                    now = time.monotonic()
                    char_delta = len(accumulated) - last_edited_accumulated_len
                    # Edit only if enough time passed AND enough new chars
                    if (now - last_edit >= MIN_EDIT_INTERVAL
                            and char_delta >= MIN_CHAR_DELTA):
                        try:
                            # Truncate for display but show progress indicator
                            if len(accumulated) <= 3800:
                                display = accumulated
                            else:
                                display = accumulated[:3800] + "…"
                            if last_status_text != display:
                                await status_msg.edit_text(display)
                                last_status_text = display
                                last_edited_accumulated_len = len(accumulated)
                            last_edit = now
                        except Exception:
                            pass

                elif etype == "done":
                    response_text = (
                        self._safe_get(edata, "response", accumulated)
                        if edata is not None and isinstance(edata, dict)
                        else (accumulated if edata is None else accumulated)
                    )
                    if not response_text and accumulated:
                        response_text = accumulated

                elif etype == "error":
                    error_msg = self._safe_get(edata, "message", "Unknown error")
                    await self._safe_markdown_edit(status_msg, f"⚠️ {error_msg}")
                    return None

            except Exception:
                logger.exception("Failed to process SSE event: %s", event.get("type"))
                # Continue processing other events; don't crash the whole stream

        return response_text or accumulated

    async def _commit_response(
        self, update: Update, status_msg, final_response: str
    ):
        """
        Commit the final response to Telegram.

        Strategy:
        - If response fits in one message (≤4096): edit the streaming status msg
        - If response is longer: pre-split and send as multi-part with pagination
          indicators. This avoids the jarring UX of deleting the streaming bubble.
        """
        if len(final_response) <= 4090:
            # Fits in one message — edit the status bubble in place
            await self._safe_markdown_edit(status_msg, final_response)
        else:
            # Response exceeds Telegram limit — use split + send approach
            # First, try to show the first chunk in the status bubble so the
            # streaming UX isn't completely lost, then send the rest as replies
            parts = split_long_message(final_response)
            # Edit status msg to show first part + continuation hint
            first_part = parts[0]
            if len(first_part) > 4000:
                first_part = first_part[:4000] + "…"
            await self._safe_markdown_edit(
                status_msg, first_part + "\n\n_⏬ (continued below)_"
            )
            # Send remaining parts as new messages
            for part in parts[1:]:
                await self._safe_markdown_reply(update, part)

    async def _handle_synchronous(
        self, update: Update, chat_id: int, text: str, uid: str
    ):
        """Fallback: use the synchronous /chat endpoint."""
        try:
            client = await self._get_client()
            # Use a longer timeout for the sync chat endpoint
            resp = await client.post(
                f"{self._api_base}/chat",
                json={"message": text},
                headers={"X-Agemem-User-ID": uid},
                timeout=120.0,
            )
            if resp.status_code != 200:
                await update.message.reply_text(
                    f"⚠️ AgeMem server returned {resp.status_code}."
                )
                return
            data = resp.json()
        except httpx.ConnectError:
            await update.message.reply_text(
                "⚠️ The AgeMem server is not available right now. Please try again in a moment."
            )
            return
        except Exception as exc:
            await update.message.reply_text(f"⚠️ Error: {exc}")
            return

        response_text = data.get("response", "")
        if response_text:
            for chunk in split_long_message(response_text):
                await self._safe_markdown_reply(update, chunk)
        else:
            await update.message.reply_text(
                "I couldn't generate a response. Could you rephrase?"
            )

    async def _handle_photo_sync(
        self, update: Update, chat_id: int, uid: str, caption: str, img_b64: str
    ):
        """Fallback: handle photo through the synchronous /chat endpoint."""
        try:
            client = await self._get_client()
            resp = await client.post(
                f"{self._api_base}/chat",
                json={"message": caption, "images": [img_b64]},
                headers={"X-Agemem-User-ID": uid},
                timeout=120.0,
            )
            if resp.status_code != 200:
                await update.message.reply_text(
                    f"⚠️ AgeMem server returned {resp.status_code}."
                )
                return
            data = resp.json()
        except httpx.ConnectError:
            await update.message.reply_text(
                "⚠️ The AgeMem server is not available right now. Please try again in a moment."
            )
            return
        except Exception as exc:
            await update.message.reply_text(f"⚠️ Error: {exc}")
            return

        response_text = data.get("response", "")
        if response_text:
            for chunk in split_long_message(response_text):
                await self._safe_markdown_reply(update, chunk)
        else:
            await update.message.reply_text(
                "I couldn't generate a response. Could you rephrase?"
            )

    # ── Error handler ─────────────────────────────────────────────────────

    async def error_handler(self, update: object, context: ContextTypes.DEFAULT_TYPE):
        """Global error handler for PTB."""
        logger.error("Telegram bot error", exc_info=context.error)

        # Notify user if possible
        if update and hasattr(update, "effective_chat") and update.effective_chat:
            try:
                await context.bot.send_message(
                    chat_id=update.effective_chat.id,
                    text="⚠️ An internal error occurred. Please try again.",
                )
            except Exception:
                pass



