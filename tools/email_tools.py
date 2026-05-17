"""
tools/email_tools.py
─────────────────────
IONOS email client tools for the AgeMem agent.

Provides tools to read, send, and reply to emails via IONOS IMAP/SMTP.
Uses only Python standard library (imaplib, smtplib, email).

Configuration (environment variables):
    IONOS_EMAIL      — IONOS email address (e.g. you@yourdomain.com)
    IONOS_PASSWORD   — IONOS email password
    IONOS_IMAP_HOST  — IMAP server host (default: imap.ionos.com)
    IONOS_IMAP_PORT  — IMAP server port (default: 993)
    IONOS_SMTP_HOST  — SMTP server host (default: smtp.ionos.com)
    IONOS_SMTP_PORT  — SMTP server port (default: 587)

Security:
    - TLS/SSL enforced for both IMAP and SMTP
    - Credentials loaded from environment only, never hardcoded
    - Results capped to prevent context explosion
"""

from __future__ import annotations

import imaplib
import smtplib
import email
from email.header import decode_header
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
import logging
import os
from typing import Optional

logger = logging.getLogger(__name__)

# ── Configuration from environment ─────────────────────────────────────────

EMAIL_ADDRESS = os.environ.get("IONOS_EMAIL", "")
EMAIL_PASSWORD = os.environ.get("IONOS_PASSWORD", "")
IMAP_HOST = os.environ.get("IONOS_IMAP_HOST", "imap.ionos.com")
IMAP_PORT = int(os.environ.get("IONOS_IMAP_PORT", "993"))
SMTP_HOST = os.environ.get("IONOS_SMTP_HOST", "smtp.ionos.com")
SMTP_PORT = int(os.environ.get("IONOS_SMTP_PORT", "587"))

# ── Limits ─────────────────────────────────────────────────────────────────

READ_EMAILS_DEFAULT_LIMIT = 20
READ_EMAILS_MAX_LIMIT = 50
EMAIL_BODY_MAX_CHARS = 3000       # Truncate per-email body for context safety
REPLY_BODY_MAX_CHARS = 5000       # Reasonable cap on generated reply
RESULTS_TOTAL_MAX_CHARS = 6000    # Total result cap for the tool output


# ── Helpers ─────────────────────────────────────────────────────────────────


def _decode_str(value) -> str:
    """Decode encoded email header strings to plain text."""
    if value is None:
        return ""
    parts = decode_header(value)
    decoded = []
    for part, charset in parts:
        if isinstance(part, bytes):
            decoded.append(part.decode(charset or "utf-8", errors="replace"))
        else:
            decoded.append(part)
    return "".join(decoded)


def _get_body(msg) -> str:
    """Extract the plain-text body from an email message."""
    if msg.is_multipart():
        for part in msg.walk():
            content_type = part.get_content_type()
            disposition = str(part.get("Content-Disposition", ""))
            if content_type == "text/plain" and "attachment" not in disposition:
                charset = part.get_content_charset() or "utf-8"
                return part.get_payload(decode=True).decode(charset, errors="replace")
    else:
        charset = msg.get_content_charset() or "utf-8"
        return msg.get_payload(decode=True).decode(charset, errors="replace")
    return ""


def _truncate(text: str, max_chars: int) -> str:
    """Truncate text to max_chars, adding ellipsis if truncated."""
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "... [truncated]"


def _check_credentials() -> Optional[str]:
    """Verify credentials are configured. Returns error message or None."""
    if not EMAIL_ADDRESS or not EMAIL_PASSWORD:
        return (
            "Email credentials not configured. Set IONOS_EMAIL and "
            "IONOS_PASSWORD environment variables."
        )
    return None


# ── Tool implementations ───────────────────────────────────────────────────


def fetch_emails(folder: str = "INBOX", limit: int = 20) -> str:
    """
    Connect to IMAP and download recent emails.

    Args:
        folder: IMAP folder name (default "INBOX")
        limit: Maximum number of most recent emails to return (1-50)

    Returns:
        Formatted string with email list and bodies, capped to prevent
        context explosion. Each email includes: uid, subject, from, date, body.
    """
    creds_error = _check_credentials()
    if creds_error:
        return f"[EMAIL ERROR] {creds_error}"

    limit = max(1, min(limit, READ_EMAILS_MAX_LIMIT))
    emails = []

    try:
        with imaplib.IMAP4_SSL(IMAP_HOST, IMAP_PORT) as imap:
            imap.login(EMAIL_ADDRESS, EMAIL_PASSWORD)
            imap.select(folder)

            status, message_ids = imap.search(None, "ALL")
            if status != "OK":
                return "[EMAIL ERROR] No emails found or search failed."

            ids = message_ids[0].split()
            recent_ids = ids[-limit:] if len(ids) >= limit else ids

            for uid in reversed(recent_ids):  # newest first
                status, data = imap.fetch(uid, "(RFC822)")
                if status != "OK":
                    continue

                raw_email = data[0][1]
                msg = email.message_from_bytes(raw_email)

                emails.append({
                    "uid": uid.decode(),
                    "subject": _decode_str(msg.get("Subject")),
                    "from": _decode_str(msg.get("From")),
                    "date": msg.get("Date") or "",
                    "message_id": msg.get("Message-ID") or "",
                    "body": _get_body(msg),
                })

            imap.logout()

    except imaplib.IMAP4.error as e:
        logger.error(f"IMAP error: {e}")
        return f"[EMAIL ERROR] IMAP authentication or connection failed. Check credentials and that IMAP is enabled in IONOS settings. Error: {e}"
    except Exception as e:
        logger.error(f"Email fetch error: {e}")
        return f"[EMAIL ERROR] {e}"

    if not emails:
        return "[EMAIL] No emails found in inbox."

    # Build result with cap
    lines = [f"[EMAILS] {len(emails)} recent email(s):", "=" * 50]
    total_chars = len(lines[0]) + len(lines[1])

    for i, em in enumerate(emails, 1):
        header = (
            f"\n--- Email {i} | UID: {em['uid']} ---\n"
            f"From: {em['from']}\n"
            f"Date: {em['date']}\n"
            f"Subject: {em['subject']}\n"
        )
        body = _truncate(em["body"], EMAIL_BODY_MAX_CHARS)

        block = header + body
        if total_chars + len(block) > RESULTS_TOTAL_MAX_CHARS:
            remaining = len(emails) - i + 1
            lines.append(f"\n... [{remaining} more email(s) omitted. Use a smaller limit or reply to specific UIDs.]")
            break

        lines.append(block)
        total_chars += len(block)

    lines.append("\n" + "=" * 50)
    return "\n".join(lines)


def send_email(to: str, subject: str, body: str, custom_sender: str = None) -> str:
    """
    Send a new plain-text email via IONOS SMTP.

    Args:
        to: Recipient email address
        subject: Email subject line
        body: Plain-text email body

    Returns:
        Success or error message.
    """
    creds_error = _check_credentials()
    if creds_error:
        return f"[EMAIL ERROR] {creds_error}"

    if not to or not subject:
        return "[EMAIL ERROR] 'to' and 'subject' are required."

    body = _truncate(body, REPLY_BODY_MAX_CHARS)

    msg = MIMEMultipart()
    msg["From"] = custom_sender if custom_sender else EMAIL_ADDRESS
    msg["To"] = to
    msg["Subject"] = subject
    msg.attach(MIMEText(body, "plain"))

    try:
        with smtplib.SMTP(SMTP_HOST, SMTP_PORT, timeout=30) as smtp:
            smtp.ehlo()
            smtp.starttls()
            smtp.login(EMAIL_ADDRESS, EMAIL_PASSWORD)
            smtp.sendmail(EMAIL_ADDRESS, to, msg.as_string())

        logger.info(f"Email sent to {to}")
        return f"[EMAIL SENT] Email sent successfully to {to} with subject '{subject}'."

    except smtplib.SMTPAuthenticationError as e:
        logger.error(f"SMTP auth error: {e}")
        return f"[EMAIL ERROR] SMTP authentication failed. Check credentials. Error: {e}"
    except Exception as e:
        logger.error(f"SMTP send error: {e}")
        return f"[EMAIL ERROR] Failed to send: {e}"


def reply_to_email(folder: str, uid: str, body: str) -> str:
    """
    Reply to a specific email by its UID.

    Fetches the original email by UID, then sends a reply with proper
    In-Reply-To and References headers for email threading.

    Args:
        folder: IMAP folder containing the email (default "INBOX")
        uid: UID of the email to reply to (from fetch_emails output)
        body: Reply body text

    Returns:
        Success or error message.
    """
    creds_error = _check_credentials()
    if creds_error:
        return f"[EMAIL ERROR] {creds_error}"

    if not uid:
        return "[EMAIL ERROR] 'uid' is required. Use the UID from fetch_emails results."

    if not body:
        return "[EMAIL ERROR] 'body' is required for the reply."

    body = _truncate(body, REPLY_BODY_MAX_CHARS)

    # Fetch the original email to get threading headers and recipient
    try:
        with imaplib.IMAP4_SSL(IMAP_HOST, IMAP_PORT) as imap:
            imap.login(EMAIL_ADDRESS, EMAIL_PASSWORD)
            imap.select(folder)

            status, data = imap.fetch(uid.encode(), "(RFC822)")
            if status != "OK":
                return f"[EMAIL ERROR] Could not find email with UID '{uid}'. Use fetch_emails to get valid UIDs."

            raw_email = data[0][1]
            original = email.message_from_bytes(raw_email)

            imap.logout()

    except Exception as e:
        logger.error(f"IMAP fetch for reply error: {e}")
        return f"[EMAIL ERROR] Failed to fetch original email: {e}"

    # Extract original details
    original_from = _decode_str(original.get("From"))
    original_subject = _decode_str(original.get("Subject"))
    original_message_id = original.get("Message-ID", "")
    original_body = _get_body(original)

    # Build reply subject
    subject = original_subject
    if not subject.lower().startswith("re:"):
        subject = "Re: " + subject

    # Build reply with quoting
    quoted = "\n".join(f"> {line}" for line in original_body.splitlines())
    full_body = f"{body}\n\n--- Original Message ---\n{quoted}"

    # Build MIME message
    msg = MIMEMultipart()
    msg["From"] = EMAIL_ADDRESS
    msg["To"] = original_from
    msg["Subject"] = subject

    if original_message_id:
        msg["In-Reply-To"] = original_message_id
        msg["References"] = original_message_id

    msg.attach(MIMEText(full_body, "plain"))

    # Send
    try:
        with smtplib.SMTP(SMTP_HOST, SMTP_PORT, timeout=30) as smtp:
            smtp.ehlo()
            smtp.starttls()
            smtp.login(EMAIL_ADDRESS, EMAIL_PASSWORD)
            smtp.sendmail(EMAIL_ADDRESS, original_from, msg.as_string())

        logger.info(f"Reply sent to {original_from}")
        return f"[EMAIL SENT] Reply sent to {original_from} (Re: {original_subject[:50]}{'...' if len(original_subject) > 50 else ''})"

    except Exception as e:
        logger.error(f"SMTP reply error: {e}")
        return f"[EMAIL ERROR] Failed to send reply: {e}"


# ── OpenAI Tool Definitions ────────────────────────────────────────────────


tool_definitions = [
    {
        "type": "function",
        "function": {
            "name": "read_emails",
            "description": (
                "Read recent emails from the IONOS inbox via IMAP. "
                "Returns a list of emails with their UID, sender, subject, date, and body. "
                "Use this when the user asks to check or read their email. "
                "Results are capped to prevent context overflow. "
                "Each email's UID can be used to reply via the reply_email tool."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "folder": {
                        "type": "string",
                        "description": "IMAP folder to read from (default 'INBOX')."
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Maximum number of recent emails to return (default 20, max 50)."
                    },
                },
                "required": []
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "send_email",
            "description": (
                "Send a new plain-text email via IONOS SMTP. "
                "Use this when the user asks you to compose and send an email on their behalf. "
                "All three parameters are required."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "to": {
                        "type": "string",
                        "description": "Recipient email address."
                    },
                    "subject": {
                        "type": "string",
                        "description": "Email subject line."
                    },
                    "body": {
                        "type": "string",
                        "description": "Plain-text email body content."
                    },
                    "custom_sender": {
                        "type": "string",
                        "description": "A possible custom sender email address."
                    },
                },
                "required": ["to", "subject", "body"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "reply_to_email",
            "description": (
                "Reply to a specific email by its UID (obtained from read_emails). "
                "Fetches the original email, sets proper threading headers (In-Reply-To, References), "
                "and quotes the original message. Use this when the user wants to respond to a specific email."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "folder": {
                        "type": "string",
                        "description": "IMAP folder containing the email (default 'INBOX')."
                    },
                    "uid": {
                        "type": "string",
                        "description": "UID of the email to reply to. Get this from read_emails output."
                    },
                    "body": {
                        "type": "string",
                        "description": "Reply body text."
                    },
                },
                "required": ["uid", "body"]
            }
        }
    },
]
