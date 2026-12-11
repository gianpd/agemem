#!/usr/bin/env python3
"""
scripts/send_email_with_attachments.py
────────────────────────────────────────
Send an email with file attachments via IONOS SMTP.

Extends the email_tools.py stack with MIME multipart attachment support.
Uses the same environment-variable configuration pattern as the rest of
the AgeMem email stack (IONOS_EMAIL, IONOS_PASSWORD, etc.).

Usage (CLI):
    python3 scripts/send_email_with_attachments.py \
        recipient@example.com \
        "Subject line here" \
        "Body text here" \
        --from-name "John Doe" \
        --from-email "john@example.com" \
        --attach /path/to/report.pdf \
        --attach /path/to/photo.jpg

Usage (Python):
    from scripts.send_email_with_attachments import send_email_with_attachments

    send_email_with_attachments(
        to="recipient@example.com",
        subject="Subject line",
        body="Body text",
        attachments=["/path/to/file.pdf", "/path/to/image.png"],
        from_name="John Doe",
        from_email="john@example.com",
    )

Configuration (environment variables):
    IONOS_EMAIL      — IONOS email address (e.g. info@yourdomain.com)
    IONOS_PASSWORD   — IONOS email password
    IONOS_SMTP_HOST  — SMTP server host (default: smtp.ionos.com)
    IONOS_SMTP_PORT  — SMTP server port (default: 587)

Security:
    - TLS/SSL enforced (STARTTLS on port 587)
    - Credentials from environment only, never hardcoded
    - File paths validated before attempting SMTP connection
    - Attachment size warnings for files >10MB
"""

from __future__ import annotations

import argparse
import logging
import mimetypes
import os
import sys
from email.mime.application import MIMEApplication
from email.mime.audio import MIMEAudio
from email.mime.base import MIMEBase
from email.mime.image import MIMEImage
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.utils import formatdate
from pathlib import Path
from typing import List, Optional, Tuple

logger = logging.getLogger(__name__)

# ── Configuration from environment ─────────────────────────────────────────

EMAIL_ADDRESS = os.environ.get("IONOS_EMAIL", "")
EMAIL_PASSWORD = os.environ.get("IONOS_PASSWORD", "")
SMTP_HOST = os.environ.get("IONOS_SMTP_HOST", "smtp.ionos.com")
SMTP_PORT = int(os.environ.get("IONOS_SMTP_PORT", "587"))

# ── Limits ─────────────────────────────────────────────────────────────────

ATTACHMENT_MAX_SIZE_MB = 25          # Hard reject above this
ATTACHMENT_WARN_SIZE_MB = 10         # Warn above this
MAX_ATTACHMENTS = 10                 # Hard cap on number of attachments
BODY_MAX_CHARS = 50000               # Cap on body text

# ── MIME type detection ────────────────────────────────────────────────────


def _detect_mime_type(filepath: str) -> Tuple[str, str]:
    """
    Detect MIME type and subtype for a file.

    Returns (maintype, subtype) e.g. ("application", "pdf").
    Falls back to "application/octet-stream" for unknown types.
    """
    mime_type, encoding = mimetypes.guess_type(filepath)
    if mime_type is None:
        return "application", "octet-stream"
    maintype, subtype = mime_type.split("/", 1)
    return maintype, subtype


def _attach_file(msg: MIMEMultipart, filepath: str) -> MIMEBase:
    """
    Attach a single file to a MIMEMultipart message.

    Detects MIME type and uses the appropriate MIME class:
    - MIMEText for text/*
    - MIMEImage for image/*
    - MIMEAudio for audio/*
    - MIMEApplication for application/* and everything else
    """
    maintype, subtype = _detect_mime_type(filepath)
    filename = Path(filepath).name

    with open(filepath, "rb") as f:
        data = f.read()

    if maintype == "text":
        part = MIMEText(data.decode("utf-8", errors="replace"), _subtype=subtype)
    elif maintype == "image":
        part = MIMEImage(data, _subtype=subtype)
    elif maintype == "audio":
        part = MIMEAudio(data, _subtype=subtype)
    else:
        part = MIMEApplication(data, _subtype=subtype)

    part.add_header("Content-Disposition", "attachment", filename=filename)
    part.add_header("Content-ID", f"<{filename}>")

    return part


# ── Validation ─────────────────────────────────────────────────────────────


def _validate_attachments(attachments: List[str]) -> Tuple[List[str], List[str]]:
    """
    Validate attachment file paths.

    Returns (valid_paths, errors).
    Checks: file exists, file is readable, file size under limit.
    """
    valid = []
    errors = []

    if len(attachments) > MAX_ATTACHMENTS:
        errors.append(
            f"Too many attachments: {len(attachments)} provided, "
            f"maximum is {MAX_ATTACHMENTS}."
        )
        attachments = attachments[:MAX_ATTACHMENTS]

    for filepath in attachments:
        path = Path(filepath)

        if not path.exists():
            errors.append(f"File not found: {filepath}")
            continue

        if not path.is_file():
            errors.append(f"Not a file: {filepath}")
            continue

        if not os.access(filepath, os.R_OK):
            errors.append(f"File not readable: {filepath}")
            continue

        size_mb = path.stat().st_size / (1024 * 1024)
        if size_mb > ATTACHMENT_MAX_SIZE_MB:
            errors.append(
                f"File too large: {filepath} ({size_mb:.1f}MB). "
                f"Maximum is {ATTACHMENT_MAX_SIZE_MB}MB."
            )
            continue

        if size_mb > ATTACHMENT_WARN_SIZE_MB:
            logger.warning(
                f"Large attachment: {filepath} ({size_mb:.1f}MB). "
                f"Some mail servers may reject messages with large attachments."
            )

        valid.append(filepath)

    return valid, errors


def _validate_email(email_str: str) -> bool:
    """Basic email address validation. Does not verify deliverability."""
    import re
    pattern = r"^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$"
    return bool(re.match(pattern, email_str))


# ── Main function ──────────────────────────────────────────────────────────


def send_email_with_attachments(
    to: str,
    subject: str,
    body: str,
    attachments: Optional[List[str]] = None,
    from_name: Optional[str] = None,
    from_email: Optional[str] = None,
    cc: Optional[List[str]] = None,
    bcc: Optional[List[str]] = None,
    dry_run: bool = False,
) -> dict:
    """
    Send an email with file attachments via IONOS SMTP.

    Args:
        to: Recipient email address (required).
        subject: Email subject line (required).
        body: Plain-text email body (required).
        attachments: List of absolute or relative file paths to attach.
        from_name: Display name for the sender.
        from_email: Email address for the sender.
        cc: List of CC recipient email addresses.
        bcc: List of BCC recipient email addresses.
        dry_run: If True, validate everything but don't actually send.

    Returns:
        dict with keys:
            success (bool): Whether the send succeeded.
            message (str): Human-readable result description.
            attachments_sent (list): Paths of files successfully attached.
            attachment_errors (list): Validation errors for attachments.
            dry_run (bool): Whether this was a dry run.

    Raises:
        Never raises — all errors are captured in the return dict.
    """
    import smtplib

    result = {
        "success": False,
        "message": "",
        "attachments_sent": [],
        "attachment_errors": [],
        "dry_run": dry_run,
    }

    # ── Validate credentials ───────────────────────────────────────────
    if not EMAIL_ADDRESS or not EMAIL_PASSWORD:
        result["message"] = (
            "Email credentials not configured. "
            "Set IONOS_EMAIL and IONOS_PASSWORD environment variables."
        )
        return result

    # ── Validate required params ───────────────────────────────────────
    if not to:
        result["message"] = "Recipient address 'to' is required."
        return result

    if not subject:
        result["message"] = "Email 'subject' is required."
        return result

    if not body and not attachments:
        result["message"] = "Email must have a body or at least one attachment."
        return result

    # ── Validate recipient ─────────────────────────────────────────────
    if not _validate_email(to):
        result["message"] = f"Invalid recipient email address: {to}"
        return result

    # Validate CC
    cc_list = cc or []
    for addr in cc_list:
        if not _validate_email(addr):
            result["message"] = f"Invalid CC email address: {addr}"
            return result

    # Validate BCC
    bcc_list = bcc or []
    for addr in bcc_list:
        if not _validate_email(addr):
            result["message"] = f"Invalid BCC email address: {addr}"
            return result

    # ── Validate attachments ───────────────────────────────────────────
    attachments = attachments or []
    valid_attachments, attach_errors = _validate_attachments(attachments)
    result["attachment_errors"] = attach_errors

    if attach_errors and not valid_attachments and not body:
        result["message"] = (
            "All attachments failed validation and no body was provided. "
            f"Errors: {'; '.join(attach_errors)}"
        )
        return result

    # ── Build From header ──────────────────────────────────────────────
    if from_name and from_email:
        from_header = f'"{from_name}" <{from_email}>'
    elif from_email:
        from_header = from_email
    else:
        from_header = EMAIL_ADDRESS

    # ── Build MIME message ─────────────────────────────────────────────
    msg = MIMEMultipart("mixed")
    msg["From"] = from_header
    msg["To"] = to
    msg["Subject"] = subject
    msg["Date"] = formatdate(localtime=True)

    if from_email:
        msg["Reply-To"] = from_email

    if cc_list:
        msg["Cc"] = ", ".join(cc_list)

    # Attach body as text/plain
    if body:
        truncated_body = body[:BODY_MAX_CHARS]
        if len(body) > BODY_MAX_CHARS:
            truncated_body += "\n\n... [body truncated]"
        msg.attach(MIMEText(truncated_body, "plain", "utf-8"))

    # Attach files
    for filepath in valid_attachments:
        try:
            part = _attach_file(msg, filepath)
            msg.attach(part)
            result["attachments_sent"].append(filepath)
        except Exception as e:
            error_msg = f"Failed to attach {filepath}: {e}"
            logger.error(error_msg)
            result["attachment_errors"].append(error_msg)

    if result["attachment_errors"] and not result["attachments_sent"] and not body:
        result["message"] = (
            "All attachments failed to attach and no body was provided. "
            f"Errors: {'; '.join(result['attachment_errors'])}"
        )
        return result

    # ── Dry run ────────────────────────────────────────────────────────
    if dry_run:
        result["success"] = True
        result["message"] = (
            f"[DRY RUN] Would send email to {to} "
            f"with subject '{subject}'"
        )
        if result["attachments_sent"]:
            result["message"] += (
                f" and {len(result['attachments_sent'])} attachment(s): "
                f"{', '.join(Path(p).name for p in result['attachments_sent'])}"
            )
        if result["attachment_errors"]:
            result["message"] += (
                f". Warnings: {'; '.join(result['attachment_errors'])}"
            )
        result["message"] += "."
        return result

    # ── Send via SMTP ──────────────────────────────────────────────────
    try:
        # Resolve recipients: to + cc + bcc
        all_recipients = [to]
        if cc_list:
            all_recipients.extend(cc_list)
        if bcc_list:
            all_recipients.extend(bcc_list)

        with smtplib.SMTP(SMTP_HOST, SMTP_PORT, timeout=60) as smtp:
            smtp.ehlo()
            smtp.starttls()
            smtp.ehlo()
            smtp.login(EMAIL_ADDRESS, EMAIL_PASSWORD)
            smtp.sendmail(EMAIL_ADDRESS, all_recipients, msg.as_string())

        logger.info(f"Email sent to {to} with {len(valid_attachments)} attachment(s)")
        result["success"] = True
        result["message"] = (
            f"[EMAIL SENT] Email sent successfully to {to} "
            f"with subject '{subject}'"
        )
        if result["attachments_sent"]:
            result["message"] += (
                f" and {len(result['attachments_sent'])} attachment(s): "
                f"{', '.join(Path(p).name for p in result['attachments_sent'])}"
            )
        if result["attachment_errors"]:
            result["message"] += (
                f". Some attachments had errors: "
                f"{'; '.join(result['attachment_errors'])}"
            )
        result["message"] += "."

    except smtplib.SMTPAuthenticationError as e:
        logger.error(f"SMTP auth error: {e}")
        result["message"] = (
            f"[EMAIL ERROR] SMTP authentication failed. "
            f"Check IONOS_EMAIL and IONOS_PASSWORD. Error: {e}"
        )
    except smtplib.SMTPRecipientsRefused as e:
        logger.error(f"SMTP recipient refused: {e}")
        result["message"] = f"[EMAIL ERROR] Recipient refused: {e}"
    except smtplib.SMTPSenderRefused as e:
        logger.error(f"SMTP sender refused: {e}")
        result["message"] = f"[EMAIL ERROR] Sender refused: {e}"
    except smtplib.SMTPDataError as e:
        logger.error(f"SMTP data error: {e}")
        result["message"] = (
            f"[EMAIL ERROR] Message rejected by server (possibly too large). "
            f"Try reducing attachment sizes. Error: {e}"
        )
    except smtplib.SMTPConnectError as e:
        logger.error(f"SMTP connection error: {e}")
        result["message"] = (
            f"[EMAIL ERROR] Could not connect to SMTP server {SMTP_HOST}:{SMTP_PORT}. "
            f"Check network and firewall. Error: {e}"
        )
    except smtplib.SMTPException as e:
        logger.error(f"SMTP error: {e}")
        result["message"] = f"[EMAIL ERROR] SMTP error: {e}"
    except Exception as e:
        logger.error(f"Unexpected error sending email: {e}")
        result["message"] = f"[EMAIL ERROR] Unexpected error: {e}"

    return result


# ── CLI ─────────────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(
        description="Send an email with file attachments via IONOS SMTP.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic email
  python3 scripts/send_email_with_attachments.py \\
      client@example.com "Meeting notes" "Attached are the meeting notes." \\
      --from-name "John Doe" --from-email "john@example.com" \\
      --attach /path/to/notes.pdf

  # With CC and multiple attachments
  python3 scripts/send_email_with_attachments.py \\
      client@example.com "Project files" "Here are the project deliverables." \\
      --from-name "Jane Smith" --from-email "jane@example.com" \\
      --cc "manager@example.com" \\
      --attach ./report.pdf \\
      --attach ./budget.xlsx \\
      --attach ./screenshot.png

  # Dry run (validate only, no send)
  python3 scripts/send_email_with_attachments.py \\
      client@example.com "Test" "Body" \\
      --attach ./doc.pdf --dry-run

Environment variables:
  IONOS_EMAIL      Your IONOS email address
  IONOS_PASSWORD   Your IONOS email password
  IONOS_SMTP_HOST  SMTP server host (default: smtp.ionos.com)
  IONOS_SMTP_PORT  SMTP server port (default: 587)
        """,
    )

    parser.add_argument("to", help="Recipient email address")
    parser.add_argument("subject", help="Email subject line")
    parser.add_argument("body", nargs="?", default="", help="Email body text")
    parser.add_argument("--from-name", help="Sender display name")
    parser.add_argument("--from-email", help="Sender email address (sets Reply-To)")
    parser.add_argument("--cc", action="append", default=[], help="CC recipient(s)")
    parser.add_argument("--bcc", action="append", default=[], help="BCC recipient(s)")
    parser.add_argument(
        "--attach", action="append", default=[],
        help="File(s) to attach (repeatable)",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Validate everything but don't actually send",
    )

    args = parser.parse_args()

    # Read body from stdin if "-" is given as body
    body = args.body
    if body == "-":
        body = sys.stdin.read()

    result = send_email_with_attachments(
        to=args.to,
        subject=args.subject,
        body=body,
        attachments=args.attach if args.attach else None,
        from_name=args.from_name,
        from_email=args.from_email,
        cc=args.cc if args.cc else None,
        bcc=args.bcc if args.bcc else None,
        dry_run=args.dry_run,
    )

    print(result["message"])

    if result["attachment_errors"]:
        print(f"\n[WARNINGS] {len(result['attachment_errors'])} issue(s):")
        for err in result["attachment_errors"]:
            print(f"  - {err}")

    sys.exit(0 if result["success"] else 1)


if __name__ == "__main__":
    main()
