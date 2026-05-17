"""
tests/test_email_custom_sender.py
──────────────────────────────────
Verify custom sender formatting in send_email and reply_to_email.

The From header must use the same format as the KENNY reference:
    f'"{from_name}" <{from_email}>'

Coverage
────────
T01  send_email with from_name + from_email → From = '"Name" <email>'
T02  send_email with custom_sender → From = raw value (backward compat)
T03  send_email with from_email only → From = email (no name)
T04  send_email without any custom params → From = EMAIL_ADDRESS
T05  reply_to_email with from_name + from_email → From = '"Name" <email>'
T06  reply_to_email without custom params → From = EMAIL_ADDRESS
T07  send_email with from_email sets Reply-To header
T08  reply_to_email with from_email sets Reply-To header
"""

from __future__ import annotations

import email
import os
import sys
import unittest
from unittest.mock import MagicMock, patch, ANY

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))


class TestEmailCustomSender(unittest.TestCase):
    """T01–T08: Custom sender formatting for send_email and reply_to_email."""

    def setUp(self):
        # Ensure env vars are set so _check_credentials passes
        os.environ["IONOS_EMAIL"] = "default@example.com"
        os.environ["IONOS_PASSWORD"] = "testpass"
        # Force reload the module to pick up env changes
        import tools.email_tools as et
        self.et = et
        # Re-read env after potential caching
        self.et.EMAIL_ADDRESS = "default@example.com"
        self.et.EMAIL_PASSWORD = "testpass"

    def tearDown(self):
        # Clean up env
        os.environ.pop("IONOS_EMAIL", None)
        os.environ.pop("IONOS_PASSWORD", None)

    # ── Helpers ───────────────────────────────────────────────────────────

    def _parse_from_header(self, raw_email_text: str) -> str:
        """Extract From header from raw MIME text."""
        msg = email.message_from_string(raw_email_text)
        return msg["From"]

    def _parse_reply_to_header(self, raw_email_text: str) -> str:
        """Extract Reply-To header from raw MIME text."""
        msg = email.message_from_string(raw_email_text)
        return msg["Reply-To"]

    # ── T01–T04: send_email ──────────────────────────────────────────────

    def test_T01_send_email_with_name_and_email(self):
        """T01: from_name + from_email → From = '"Name" <email>'"""
        with patch("smtplib.SMTP") as mock_smtp:
            mock_server = MagicMock()
            mock_smtp.return_value.__enter__.return_value = mock_server

            self.et.send_email(
                to="client@example.com",
                subject="Test",
                body="Hello",
                from_name="John Doe",
                from_email="john@example.com",
            )

            # Verify the sendmail call
            mock_server.sendmail.assert_called_once()
            args, _ = mock_server.sendmail.call_args
            raw_bytes = args[2]
            from_header = self._parse_from_header(raw_bytes)
            self.assertEqual(from_header, '"John Doe" <john@example.com>')

    def test_T02_send_email_with_custom_sender_raw(self):
        """T02: custom_sender is passed through as-is (backward compat)."""
        with patch("smtplib.SMTP") as mock_smtp:
            mock_server = MagicMock()
            mock_smtp.return_value.__enter__.return_value = mock_server

            self.et.send_email(
                to="client@example.com",
                subject="Test",
                body="Hello",
                custom_sender='"Jane Smith" <jane@example.com>',
            )

            mock_server.sendmail.assert_called_once()
            args, _ = mock_server.sendmail.call_args
            from_header = self._parse_from_header(args[2])
            self.assertEqual(from_header, '"Jane Smith" <jane@example.com>')

    def test_T03_send_email_with_email_only(self):
        """T03: from_email only (no name) → From = email."""
        with patch("smtplib.SMTP") as mock_smtp:
            mock_server = MagicMock()
            mock_smtp.return_value.__enter__.return_value = mock_server

            self.et.send_email(
                to="client@example.com",
                subject="Test",
                body="Hello",
                from_email="bare@example.com",
            )

            mock_server.sendmail.assert_called_once()
            args, _ = mock_server.sendmail.call_args
            from_header = self._parse_from_header(args[2])
            self.assertEqual(from_header, "bare@example.com")

    def test_T04_send_email_without_custom_params(self):
        """T04: No custom sender → From = EMAIL_ADDRESS (default)."""
        with patch("smtplib.SMTP") as mock_smtp:
            mock_server = MagicMock()
            mock_smtp.return_value.__enter__.return_value = mock_server

            self.et.send_email(
                to="client@example.com",
                subject="Test",
                body="Hello",
            )

            mock_server.sendmail.assert_called_once()
            args, _ = mock_server.sendmail.call_args
            from_header = self._parse_from_header(args[2])
            self.assertEqual(from_header, "default@example.com")

    # ── T07: Reply-To header ─────────────────────────────────────────────

    def test_T07_send_email_sets_reply_to(self):
        """T07: from_email sets Reply-To header."""
        with patch("smtplib.SMTP") as mock_smtp:
            mock_server = MagicMock()
            mock_smtp.return_value.__enter__.return_value = mock_server

            self.et.send_email(
                to="client@example.com",
                subject="Test",
                body="Hello",
                from_name="John Doe",
                from_email="john@example.com",
            )

            mock_server.sendmail.assert_called_once()
            args, _ = mock_server.sendmail.call_args
            reply_to = self._parse_reply_to_header(args[2])
            self.assertEqual(reply_to, "john@example.com")

    # ── T05–T06, T08: reply_to_email ─────────────────────────────────────

    def test_T05_reply_to_email_with_name_and_email(self):
        """T05: reply_to_email with from_name + from_email → From = '"Name" <email>'"""
        with patch("smtplib.SMTP") as mock_smtp, \
             patch("imaplib.IMAP4_SSL") as mock_imap:
            mock_smtp_server = MagicMock()
            mock_smtp.return_value.__enter__.return_value = mock_smtp_server

            # Mock IMAP to return a valid original email
            mock_imap_server = MagicMock()
            mock_imap.return_value.__enter__.return_value = mock_imap_server
            mock_imap_server.search.return_value = ("OK", [b""])
            mock_imap_server.select.return_value = ("OK", [b""])

            # Build a fake original email
            original_msg = email.mime.multipart.MIMEMultipart()
            original_msg["From"] = "original@example.com"
            original_msg["To"] = "default@example.com"
            original_msg["Subject"] = "Hello"
            original_msg["Message-ID"] = "<abc123@example.com>"
            original_msg.attach(email.mime.text.MIMEText("Original body", "plain"))
            original_bytes = original_msg.as_bytes()

            mock_imap_server.fetch.return_value = ("OK", [(b"1", original_bytes)])

            self.et.reply_to_email(
                folder="INBOX",
                uid="1",
                body="My reply",
                from_name="John Doe",
                from_email="john@example.com",
            )

            mock_smtp_server.sendmail.assert_called_once()
            args, _ = mock_smtp_server.sendmail.call_args
            from_header = self._parse_from_header(args[2])
            self.assertEqual(from_header, '"John Doe" <john@example.com>')

            # Also verify In-Reply-To is set
            msg = email.message_from_string(args[2])
            self.assertEqual(msg["In-Reply-To"], "<abc123@example.com>")

    def test_T06_reply_to_email_without_custom_params(self):
        """T06: reply_to_email without custom params → From = EMAIL_ADDRESS."""
        with patch("smtplib.SMTP") as mock_smtp, \
             patch("imaplib.IMAP4_SSL") as mock_imap:
            mock_smtp_server = MagicMock()
            mock_smtp.return_value.__enter__.return_value = mock_smtp_server

            mock_imap_server = MagicMock()
            mock_imap.return_value.__enter__.return_value = mock_imap_server
            mock_imap_server.search.return_value = ("OK", [b""])
            mock_imap_server.select.return_value = ("OK", [b""])

            original_msg = email.mime.multipart.MIMEMultipart()
            original_msg["From"] = "original@example.com"
            original_msg["Subject"] = "Hello"
            original_msg["Message-ID"] = "<abc123@example.com>"
            original_msg.attach(email.mime.text.MIMEText("Original body", "plain"))
            original_bytes = original_msg.as_bytes()

            mock_imap_server.fetch.return_value = ("OK", [(b"1", original_bytes)])

            self.et.reply_to_email(
                folder="INBOX",
                uid="1",
                body="My reply",
            )

            mock_smtp_server.sendmail.assert_called_once()
            args, _ = mock_smtp_server.sendmail.call_args
            from_header = self._parse_from_header(args[2])
            self.assertEqual(from_header, "default@example.com")

    def test_T08_reply_to_email_sets_reply_to(self):
        """T08: reply_to_email with from_email sets Reply-To header."""
        with patch("smtplib.SMTP") as mock_smtp, \
             patch("imaplib.IMAP4_SSL") as mock_imap:
            mock_smtp_server = MagicMock()
            mock_smtp.return_value.__enter__.return_value = mock_smtp_server

            mock_imap_server = MagicMock()
            mock_imap.return_value.__enter__.return_value = mock_imap_server
            mock_imap_server.search.return_value = ("OK", [b""])
            mock_imap_server.select.return_value = ("OK", [b""])

            original_msg = email.mime.multipart.MIMEMultipart()
            original_msg["From"] = "original@example.com"
            original_msg["Subject"] = "Hello"
            original_msg["Message-ID"] = "<abc123@example.com>"
            original_msg.attach(email.mime.text.MIMEText("Original body", "plain"))
            original_bytes = original_msg.as_bytes()

            mock_imap_server.fetch.return_value = ("OK", [(b"1", original_bytes)])

            self.et.reply_to_email(
                folder="INBOX",
                uid="1",
                body="My reply",
                from_name="John Doe",
                from_email="john@example.com",
            )

            mock_smtp_server.sendmail.assert_called_once()
            args, _ = mock_smtp_server.sendmail.call_args
            reply_to = self._parse_reply_to_header(args[2])
            self.assertEqual(reply_to, "john@example.com")


if __name__ == "__main__":
    unittest.main()
