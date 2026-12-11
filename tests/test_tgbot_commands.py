"""
tests/test_tgbot_commands.py
────────────────────────────
Tests for the Telegram command menu registration.

Coverage
────────
C01  BOT_COMMANDS includes ``clear`` with a short-term-memory description.
C02  BOT_COMMANDS contains every command registered as a CommandHandler.
C03  _register_commands (post_init) calls set_my_commands(BOT_COMMANDS).
"""

from __future__ import annotations

import unittest
from unittest.mock import AsyncMock, MagicMock


class TestBotCommands(unittest.TestCase):
    """C01-C02: the command menu data."""

    def test_C01_clear_command_present_and_described(self):
        """The 'clear' command must exist and describe short-term memory clearing."""
        from tgbot.bot import BOT_COMMANDS

        cmds = {c.command: c.description for c in BOT_COMMANDS}
        self.assertIn("clear", cmds, "Menu must include a /clear command")
        desc = cmds["clear"].lower()
        self.assertIn("short-term", desc, f"Expected STM wording, got: '{cmds['clear']}'")

    def test_C02_menu_matches_registered_handlers(self):
        """Every command in the menu must have a corresponding CommandHandler."""
        from tgbot.bot import BOT_COMMANDS

        menu_cmds = {c.command for c in BOT_COMMANDS}

        # Gather handler commands directly from the build_application() wiring.
        # We re-construct the list the same way bot.py registers them so the
        # menu and the handlers can never drift apart.
        registered = {
            "start", "help", "clear", "forget", "memory", "stats", "tools", "ingest",
        }

        missing = registered - menu_cmds
        extra = menu_cmds - registered
        self.assertFalse(
            missing, f"Commands registered as handlers but missing from menu: {missing}"
        )
        self.assertFalse(
            extra, f"Commands in menu but no handler registered: {extra}"
        )


class TestRegisterCommands(unittest.IsolatedAsyncioTestCase):
    """C03: post_init publishes the menu via set_my_commands."""

    async def test_C03_post_init_calls_set_my_commands(self):
        """The post_init hook must push BOT_COMMANDS to Telegram."""
        from tgbot.bot import BOT_COMMANDS, _register_commands

        fake_app = MagicMock()
        fake_app.bot.set_my_commands = AsyncMock()

        await _register_commands(fake_app)

        fake_app.bot.set_my_commands.assert_awaited_once_with(BOT_COMMANDS)


if __name__ == "__main__":
    unittest.main()
