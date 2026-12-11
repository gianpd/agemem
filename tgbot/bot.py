"""
tgbot/bot.py
────────────
Main Telegram bot application for AgeMem.

Consumes the AgeMem REST API (including SSE streaming) to provide the full
orchestrator experience over Telegram. Supports both polling and webhook modes.

Configuration (environment variables, with config.yaml fallback):
    TELEGRAM_BOT_TOKEN      — Bot token from @BotFather (required)
    TELEGRAM_MODE            — "polling" (default) or "webhook"
    TELEGRAM_WEBHOOK_URL     — Public URL for webhook mode
    TELEGRAM_WEBHOOK_PORT    — Webhook listen port (default 8443)
    AGEMEM_API_BASE          — AgeMem API base URL (default http://localhost:8010/api/v1)
    TELEGRAM_STREAMING_ENABLED — "true" (default) or "false"
    TELEGRAM_ALLOWED_USERS   — Comma-separated list of allowed Telegram user IDs

Usage:
    TELEGRAM_BOT_TOKEN=... python -m tgbot.bot
    TELEGRAM_BOT_TOKEN=... agemem-tgbot
"""

from __future__ import annotations

import asyncio
import logging
import os
import sys

from dotenv import load_dotenv

load_dotenv(override=True)

from telegram import BotCommand, Update
from telegram.ext import (
    Application,
    ApplicationBuilder,
    CommandHandler,
    MessageHandler,
    filters,
    ContextTypes,
)

from tgbot.handlers import Handlers
from tgbot.streaming import TypingIndicator

# ── Logging ───────────────────────────────────────────────────────────────────

logging.basicConfig(
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger("agemem.tgbot")

# PTB is chatty at INFO; keep it at WARNING
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("telegram").setLevel(logging.WARNING)


# ── Config helpers ────────────────────────────────────────────────────────────


def _get_config():
    """Load config from environment variables with config.yaml fallback."""
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    if not token:
        # Try config.yaml
        try:
            from core.yaml_config import load_config
            cfg = load_config()
            token = getattr(cfg, "telegram", None)
            if token and hasattr(token, "bot_token"):
                token = token.bot_token
        except Exception:
            pass

    if not token:
        logger.error(
            "TELEGRAM_BOT_TOKEN not set. "
            "Pass it via environment variable or config.yaml telegram.bot_token."
        )
        sys.exit(1)

    mode = os.getenv("TELEGRAM_MODE", "polling").lower()
    webhook_url = os.getenv("TELEGRAM_WEBHOOK_URL")
    webhook_port = int(os.getenv("TELEGRAM_WEBHOOK_PORT", "8443"))
    api_base = os.getenv(
        "AGEMEM_API_BASE", "http://localhost:8010/api/v1"
    )
    streaming_enabled = (
        os.getenv("TELEGRAM_STREAMING_ENABLED", "true").lower() == "true"
    )
    allowed_users_raw = os.getenv("TELEGRAM_ALLOWED_USERS", "")
    allowed_users = (
        [int(uid.strip()) for uid in allowed_users_raw.split(",") if uid.strip()]
        if allowed_users_raw
        else []
    )

    return {
        "token": token,
        "mode": mode,
        "webhook_url": webhook_url,
        "webhook_port": webhook_port,
        "api_base": api_base,
        "streaming_enabled": streaming_enabled,
        "allowed_users": allowed_users,
    }


# ── Command menu ─────────────────────────────────────────────────────────────

# Bot commands shown in the Telegram "/" menu and menu button.
# Mirrors the CommandHandlers registered in build_application().
BOT_COMMANDS: list[BotCommand] = [
    BotCommand("start", "Start the bot / welcome"),
    BotCommand("help", "Show available commands"),
    BotCommand("clear", "Clear short-term memory"),
    BotCommand("forget", "Erase all long-term memories"),
    BotCommand("memory", "List remembered facts"),
    BotCommand("stats", "Show memory statistics"),
    BotCommand("tools", "List available tools"),
    BotCommand("ingest", "Ingest a document into your corpus"),
]


async def _register_commands(application: Application) -> None:
    """post_init hook: publish the command menu to Telegram.

    Runs after the bot initializes, so it covers both polling and webhook
    modes without duplicating setup.
    """
    await application.bot.set_my_commands(BOT_COMMANDS)


# ── Access control ────────────────────────────────────────────────────────────

async def _block_unauthorized_user(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Block messages from users not in the allowed_users list."""
    if update.effective_user:
        user_id = update.effective_user.id
        logger.warning(f"Blocked unauthorized user {user_id}")
    if update.message:
        await update.message.reply_text(
            "⛔ Access denied. You are not authorized to use this bot."
        )


# ── Bot builder ───────────────────────────────────────────────────────────────


def build_application():
    """Create and configure the PTB Application with all handlers."""
    config = _get_config()

    # Build the application and register the command menu on startup
    builder = ApplicationBuilder().token(config["token"]).post_init(_register_commands)
    app = builder.build()

    # Create handlers wired to the AgeMem API
    handlers = Handlers(
        api_base=config["api_base"],
        streaming_enabled=config["streaming_enabled"],
    )

    # Typing indicator (shared across handlers)
    typing = TypingIndicator(app)
    handlers.set_typing_indicator(typing)

    # ── User filtering middleware (if allowed_users configured) ───────────
    allowed_users = config["allowed_users"]
    if allowed_users:
        app.add_handler(
            MessageHandler(
                filters.ALL & ~filters.User(user_id=allowed_users),
                _block_unauthorized_user,
            ),
            group=-1,  # Highest priority — runs before all other handlers
        )

    # ── Register commands ────────────────────────────────────────────────
    app.add_handler(CommandHandler("start", handlers.start))
    app.add_handler(CommandHandler("help", handlers.help_cmd))
    app.add_handler(CommandHandler("clear", handlers.clear))
    app.add_handler(CommandHandler("forget", handlers.forget))
    app.add_handler(CommandHandler("memory", handlers.memory))
    app.add_handler(CommandHandler("stats", handlers.stats))
    app.add_handler(CommandHandler("tools", handlers.tools))
    app.add_handler(CommandHandler("ingest", handlers.ingest_help))

    # ── Register message handlers ─────────────────────────────────────────
    # Photo handler — must be registered before text handler to avoid conflicts
    app.add_handler(
        MessageHandler(
            filters.PHOTO & ~filters.COMMAND,
            handlers.handle_photo,
        )
    )
    # Document handler — ingest .pdf/.docx/.md into the user's corpus
    app.add_handler(
        MessageHandler(
            filters.Document.ALL & ~filters.COMMAND,
            handlers.handle_document,
        )
    )
    # Text handler — all text messages that aren't commands
    app.add_handler(
        MessageHandler(
            filters.TEXT & ~filters.COMMAND,
            handlers.handle_text,
        )
    )

    # ── Error handler ─────────────────────────────────────────────────────
    app.add_error_handler(handlers.error_handler)

    return app, config


# ── Entry points ──────────────────────────────────────────────────────────────


async def run_polling(app: Application):
    """Start the bot in long-polling mode."""
    logger.info("Starting Telegram bot in polling mode...")
    await app.initialize()
    await app.start()
    await app.updater.start_polling(drop_pending_updates=True)
    logger.info("Bot is running. Press Ctrl+C to stop.")

    # Keep running until interrupted
    stop_signal = asyncio.get_event_loop().create_future()
    try:
        await stop_signal
    except asyncio.CancelledError:
        pass


async def run_webhook(app: Application, config: dict):
    """Start the bot in webhook mode."""
    url = config["webhook_url"]
    port = config["webhook_port"]
    if not url:
        logger.error("TELEGRAM_WEBHOOK_URL is required for webhook mode.")
        sys.exit(1)

    logger.info(f"Starting Telegram bot in webhook mode on port {port}...")
    await app.initialize()
    await app.start()
    await app.updater.start_webhook(
        listen="0.0.0.0",
        port=port,
        url_path="/telegram/webhook",
        webhook_url=f"{url}/telegram/webhook",
        drop_pending_updates=True,
    )
    logger.info(f"Webhook listening on port {port}. Public URL: {url}")


def main():
    """Console script entry point: ``agemem-tgbot``."""
    import asyncio

    app, config = build_application()

    if config["mode"] == "webhook":
        asyncio.run(run_webhook(app, config))
    else:
        asyncio.run(run_polling(app))


if __name__ == "__main__":
    import asyncio as _asyncio
    main()
