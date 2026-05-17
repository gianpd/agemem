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
            "/tools — List available tools",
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
            "/tools — List available tools\n\n"
            "Just send a message to chat. I'll stream responses live!",
            parse_mode="Markdown",
        )

    async def clear(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle /clear — reset STM."""
        uid = tg_user_id(update.effective_chat.id)
        try:
            async with httpx.AsyncClient(timeout=10) as client:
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
            async with httpx.AsyncClient(timeout=10) as client:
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
            async with httpx.AsyncClient(timeout=10) as client:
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
            async with httpx.AsyncClient(timeout=10) as client:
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
            async with httpx.AsyncClient(timeout=10) as client:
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
                # Build temp message for the live stream
                status_msg = await update.message.reply_text("🖼️ Processing image...")
                last_status_text = "🖼️ Processing image..."

                async with SSEClient(self._api_base) as sse:
                    accumulated = ""
                    tool_running = False
                    last_edit = time.monotonic()
                    response_text = ""
                    diag = None

                    async for event in sse.stream(caption, uid, images=[img_b64]):
                        etype = event.get("type", "")
                        edata = event.get("data")

                        if etype == "token":
                            if edata is not None:
                                accumulated += str(edata)
                            now = time.monotonic()
                            if now - last_edit >= 0.5 or len(accumulated) >= 300:
                                try:
                                    if len(accumulated) > 3800:
                                        display = accumulated[:3800] + "..."
                                    else:
                                        display = accumulated
                                    if last_status_text != display:
                                        await status_msg.edit_text(display)
                                        last_status_text = display
                                    last_edit = now
                                except Exception:
                                    pass

                        elif etype == "tool_start":
                            tool_running = True
                            tool_name = edata.get("name", "tool") if edata else "tool"
                            new_text = f"🔧 Running {tool_name}..."
                            try:
                                if last_status_text != new_text:
                                    await status_msg.edit_text(new_text)
                                    last_status_text = new_text
                            except Exception:
                                pass

                        elif etype == "tool_result":
                            tool_name = edata.get("name", "tool") if edata else "tool"
                            tool_success = edata.get("success", True) if edata else True
                            icon = "✅" if tool_success else "❌"
                            new_text = f"{icon} {tool_name} completed.\n\n{accumulated[:3800]}"
                            try:
                                if last_status_text != new_text:
                                    await status_msg.edit_text(new_text)
                                    last_status_text = new_text
                            except Exception:
                                pass
                            tool_running = False

                        elif etype == "done":
                            response_text = edata.get("response", accumulated) if edata else accumulated
                            diag = edata
                            if not response_text and accumulated:
                                response_text = accumulated

                        elif etype == "error":
                            error_msg = edata.get("message", "Unknown error") if edata else "Unknown error"
                            new_text = f"⚠️ {error_msg}"
                            try:
                                if last_status_text != new_text:
                                    await status_msg.edit_text(new_text)
                            except Exception:
                                pass
                            return

                    # Finalize
                    final_response = response_text or accumulated
                    if final_response:
                        try:
                            await self._safe_markdown_edit(status_msg, final_response)
                        except Exception:
                            parts = split_long_message(final_response)
                            await status_msg.delete()
                            for part in parts:
                                await self._safe_markdown_reply(update, part)
                    else:
                        await status_msg.edit_text("I couldn't generate a response. Could you rephrase?")
            else:
                await self._handle_photo_sync(update, chat_id, uid, caption, img_b64)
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

        async with SSEClient(self._api_base) as sse:
            accumulated = ""
            last_edit = time.monotonic()
            response_text = ""
            diag = None

            async for event in sse.stream(text, uid):
                etype = event.get("type", "")
                edata = event.get("data")

                if etype == "thinking":
                    if last_status_text != "💭 Thinking...":
                        await status_msg.edit_text("💭 Thinking...")
                        last_status_text = "💭 Thinking..."

                elif etype == "tool_start":
                    tool_name = edata.get("name", "tool") if edata else "tool"
                    new_text = f"🔧 Running {tool_name}..."
                    if last_status_text != new_text:
                        await status_msg.edit_text(new_text)
                        last_status_text = new_text

                elif etype == "tool_result":
                    tool_name = edata.get("name", "tool") if edata else "tool"
                    tool_success = edata.get("success", True) if edata else True
                    icon = "✅" if tool_success else "❌"
                    new_text = f"{icon} {tool_name} completed.\n\n{accumulated[:3800]}"
                    if last_status_text != new_text:
                        await status_msg.edit_text(new_text)
                        last_status_text = new_text

                elif etype == "token":
                    if edata is not None:
                        accumulated += str(edata)
                    now = time.monotonic()
                    # Edit message every 500ms or every 300 chars of accumulation
                    if now - last_edit >= 0.5 or len(accumulated) >= 300:
                        try:
                            display = accumulated[:3800]
                            if len(accumulated) > 3800:
                                display += "..."
                            if last_status_text != display:
                                await status_msg.edit_text(display)
                                last_status_text = display
                            last_edit = now
                        except Exception:
                            pass

                elif etype == "done":
                    response_text = edata.get("response", accumulated) if edata else accumulated
                    diag = edata
                    # Fall back to accumulated text if response is empty
                    if not response_text and accumulated:
                        response_text = accumulated

                elif etype == "error":
                    error_msg = edata.get("message", "Unknown error") if edata else "Unknown error"
                    new_text = f"⚠️ {error_msg}"
                    if last_status_text != new_text:
                        await status_msg.edit_text(new_text)
                        last_status_text = new_text
                    return

            # Finalize: update the message to the full response
            final_response = response_text or accumulated
            if final_response:
                try:
                    # Try to show the full response with Markdown in the status message
                    # display = final_response[:4090]
                    if last_status_text != display:
                        await self._safe_markdown_edit(status_msg, final_response)
                        last_status_text = display
                except Exception:
                    # Message too long even after truncation - split
                    parts = split_long_message(final_response)
                    await status_msg.delete()
                    for part in parts:
                        await self._safe_markdown_reply(update, part)
            else:
                await status_msg.edit_text(
                    "I couldn't generate a response. Could you rephrase?"
                )

    async def _handle_synchronous(
        self, update: Update, chat_id: int, text: str, uid: str
    ):
        """Fallback: use the synchronous /chat endpoint."""
        try:
            async with httpx.AsyncClient(timeout=120) as client:
                resp = await client.post(
                    f"{self._api_base}/chat",
                    json={"message": text},
                    headers={"X-Agemem-User-ID": uid},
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
            async with httpx.AsyncClient(timeout=120) as client:
                resp = await client.post(
                    f"{self._api_base}/chat",
                    json={"message": caption, "images": [img_b64]},
                    headers={"X-Agemem-User-ID": uid},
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



