# PRD: AgeMem Agent Email Tools

**Version:** 1.0.0
**Status:** Draft
**Date:** 2026-05-19

## Problem Statement

LLM agents powered by AgeMem need the ability to interact with real-world email on behalf of users. Without email tools, the agent is blind to inbound communication and cannot act as a proxy for the user in email-driven workflows. Users who deploy AgeMem as a background assistant (REPL, API server, Telegram bot) cannot delegate routine email tasks — reading, composing, replying — to the agent, leaving a critical communication channel out of the agent's reach.

Today, the agent has web search, browser automation, corpus documents, and introspection tools — but email is the missing "action channel" for real-world communication. The email stack bridges this gap with a secure, IMAP/SMTP-based email client exposed as LLM-callable tools.

**How might we** give the AgeMem agent the ability to read, search, compose, and reply to emails — securely, with context safety, and across all three deployment entry points (REPL, API, Telegram bot)?

## Solution

A zero-dependency IMAP/SMTP email client (`tools/email_tools.py`) exposing 6 OpenAI function-calling tools that the agent can invoke during a turn. The tools are gated by credential availability at startup and are included in the agent's tool list at Orchestrator construction time. Email content is aggressively capped to prevent context window overflow. All transports are TLS-encrypted, and credentials live exclusively in environment variables.

## Current State (What Ships Today)

The email stack is **fully implemented and shipping** in the current codebase. It has been battle-tested in production via the Telegram bot entry point. This PRD documents the existing feature for completeness and defines the roadmap for v2 improvements.

### Tools

| Tool Name | Type | Description |
|-----------|------|-------------|
| `read_emails` | IMAP READ | Fetch recent emails from a folder (default INBOX). Returns UID, sender, subject, date, body. Capped per-email and total. |
| `fetch_email_by_uid` | IMAP READ | Fetch a single email by IMAP UID. Used when batch read truncated an email. |
| `read_sent_emails` | IMAP READ | Convenience wrapper for `read_emails(folder="Sent")`. |
| `list_email_folders` | IMAP READ | Discover available IMAP folders (INBOX, Sent, Drafts, Archive, etc.). |
| `send_email` | SMTP WRITE | Compose and send a new plain-text email. Supports custom sender (from_name + from_email). |
| `reply_to_email` | SMTP WRITE | Reply to a specific email by UID. Sets In-Reply-To and References headers for threading. Quoted original body appended. |

### Architecture Integration

```
Orchestrator.chat()
    |
    +--> Tool Loop
         +--> LLM chooses email tool
         +--> ToolExecutor.execute()
              +--> _execute_read_emails()        → tools/email_tools.py::fetch_emails()
              +--> _execute_send_email()         → tools/email_tools.py::send_email()
              +--> _execute_reply_to_email()     → tools/email_tools.py::reply_to_email()
              +--> _execute_fetch_email_by_uid() → tools/email_tools.py::fetch_email_by_uid()
              +--> _execute_read_sent_emails()   → tools/email_tools.py::fetch_emails(folder="Sent")
              +--> _execute_list_email_folders() → tools/email_tools.py::list_folders()
```

**Tool gating (two paths):**

1. **YAML/API path** (`core/yaml_config.py::resolve_tool_list`): Email tools are included when `config.yaml` has `tools.email: true` OR `email.enabled: true`.
2. **REPL path** (`core/factory.py::OrchestratorFactory._resolve_tools`): Email tools are included when `IONOS_EMAIL` AND `IONOS_PASSWORD` environment variables are both set.
3. **Telegram bot path**: Proxies the API, so inherits the YAML path gating.

### Context Safety Limits

| Limit | Value | Effect |
|-------|-------|--------|
| `READ_EMAILS_DEFAULT_LIMIT` | 20 | Default batch size for `read_emails` |
| `READ_EMAILS_MAX_LIMIT` | 50 | Hard cap on batch size |
| `EMAIL_BODY_MAX_CHARS` | 5000 | Per-email body truncation |
| `REPLY_BODY_MAX_CHARS` | 5000 | Cap on generated reply body |
| `RESULTS_TOTAL_MAX_CHARS` | 12000 | Total output cap for `read_emails` |

When `RESULTS_TOTAL_MAX_CHARS` is exceeded, the tool outputs a truncation notice with instructions to use `fetch_email_by_uid` for specific emails.

### Security

- **TLS/SSL enforced** for both IMAP (port 993, IMAP4_SSL) and SMTP (port 587, STARTTLS)
- **Credentials from environment only**: `IONOS_EMAIL`, `IONOS_PASSWORD` — never hardcoded, never in config files (config.yaml uses null values, falling back to env)
- **No credential exposure**: Tool error messages reference credential issues generically; credentials are never echoed in tool output
- **Per-email body cap** prevents a single malicious/massive email from flooding the context window

### Tests

| Test File | Coverage |
|-----------|----------|
| `tests/test_email_custom_sender.py` | T01–T08: Custom sender formatting (from_name/from_email/custom_sender), Reply-To header, thread headers |
| `tests/test_email_tools_availability.py` | T01–T05: Tool availability across REPL (env vars), API (YAML enabled/disabled/override) paths |

All tests are offline — no real IMAP/SMTP connections required. Mock `smtplib.SMTP` and `imaplib.IMAP4_SSL`.

## User Stories

1. As an AgeMem user, I want the agent to read my recent emails, so that I can ask "what's new in my inbox" and get a summary without opening my email client.

2. As an AgeMem user, I want the agent to read emails from specific folders (Sent, Archive, custom labels), so that I can search across my entire email history.

3. As an AgeMem user, I want the agent to read a specific email in full when the batch listing truncated it, so that I can drill into important messages.

4. As an AgeMem user, I want the agent to discover what folders are available on my email account, so that I can navigate beyond just INBOX and Sent.

5. As an AgeMem user, I want the agent to compose and send emails on my behalf, so that I can dictate an email and have the agent send it.

6. As an AgeMem user, I want the agent to reply to a specific email with proper threading, so that my conversation threads are maintained.

7. As an AgeMem user with multiple email identities (support@, info@, personal@), I want the agent to send from a custom sender address, so that replies come from the right identity.

8. As an AgeMem user deploying via the API server, I want email tools to be opt-in via `config.yaml`, so that I don't accidentally expose email access in shared deployments.

9. As an AgeMem user running the REPL, I want email tools to auto-enable when I set the right environment variables, so that I don't need a config file for local use.

10. As an AgeMem user, I want the agent's email output to be capped so that reading hundreds of emails doesn't blow up the context window.

11. As an AgeMem user, I want email credentials to never appear in logs, tool output, or error messages, so that my account remains secure.

12. As an AgeMem user who uses IONOS email, I want the default SMTP/IMAP hosts pre-configured, so that I only need to set email and password.

13. As an AgeMem user with a non-IONOS provider (Gmail, Fastmail, etc.), I want to override the IMAP/SMTP host and port, so that the tools work with any provider.

14. As a Telegram bot user, I want the agent to read and reply to emails through the same bot interface, so that email management is available on mobile.

15. As an AgeMem developer, I want the email tool dispatch in ToolExecutor to mirror the pattern of other tool categories, so that the codebase remains consistent and maintainable.

## Implementation Decisions

### 1. Zero-Dependency Python Standard Library

All email operations use only `imaplib`, `smtplib`, and `email` from the Python standard library. No third-party email libraries (no `imapclient`, no `aiosmtplib`).

**Rationale:** Minimizes dependency surface. The standard library is well-tested and handles TLS correctly. AgeMem is an inference-only system — async email is not needed because tool calls are sequential within a turn.

### 2. IONOS-First, Provider-Agnostic

Default IMAP/SMTP hosts point to IONOS (`imap.ionos.com`, `smtp.ionos.com`) because the primary deployment uses IONOS. However, all four host/port values are overridable via environment variables (`IONOS_IMAP_HOST`, `IONOS_IMAP_PORT`, `IONOS_SMTP_HOST`, `IONOS_SMTP_PORT`) or `config.yaml` (`email.imap_host`, etc.).

### 3. Custom Sender Priority

When building the `From` header for `send_email` or `reply_to_email`:

1. `custom_sender` (raw string, backward-compatible) — highest priority
2. `from_name` + `from_email` → `'"Name" <email>'` format
3. `from_email` only → bare email
4. Neither → default `EMAIL_ADDRESS`

Additionally, when `from_email` is provided, the `Reply-To` header is set to `from_email`, so replies go to the custom address rather than the authenticated IONOS account.

### 4. Email Body Extraction

`_get_body()` extracts plain-text body from multipart and non-multipart emails. It skips attachments (checks `Content-Disposition` for "attachment"). HTML-only emails return an empty string — a known limitation accepted for v1.

### 5. Truncation Strategy

- **Per-email body:** Hard cap at `EMAIL_BODY_MAX_CHARS` (5000), with `... [truncated]` suffix.
- **Total results:** `read_emails` output is capped at `RESULTS_TOTAL_MAX_CHARS` (12000). When exceeded, remaining emails are omitted and a message instructs the agent to use `fetch_email_by_uid` for specific emails.

This two-tier cap prevents context explosion while preserving the ability to drill into any specific email.

### 6. Tool Definitions as Module-Level Constant

`tool_definitions` is a module-level list in `email_tools.py`, following the same pattern as `web_tools.py` and `browser_tools.py`. This allows both `resolve_tool_list` and `OrchestratorFactory._resolve_tools` to import them without instantiating anything.

### 7. Execution Methods in ToolExecutor

Each email tool has a thin execution method in `ToolExecutor` that unpacks arguments and delegates to the corresponding function in `email_tools.py`. Lazy imports (`from tools.email_tools import ...`) inside each method avoid loading `imaplib` at module import time.

### 8. Gating Logic

Two independent gating mechanisms:
- **REPL:** Checks `IONOS_EMAIL` and `IONOS_PASSWORD` env vars at tool resolution time.
- **API/YAML:** Checks `tools.email` flag OR `email.enabled` section in `config.yaml`. The double condition (`tools.email or email.enabled`) exists because `tools.email` is an explicit override flag while `email.enabled` is the standard config section.

### Schema — ToolsSection.email flag

```python
@dataclass
class ToolsSection:
    ...
    email: bool = False  # Disabled by default
```

### Schema — EmailSection

```python
@dataclass
class EmailSection:
    enabled: bool = False
    address: Optional[str] = None
    password: Optional[str] = None
    imap_host: str = "imap.ionos.com"
    imap_port: int = 993
    smtp_host: str = "smtp.ionos.com"
    smtp_port: int = 587
```

`address` and `password` are nullable — they exist for documentation/display purposes in `config.yaml` but are not used at runtime. Runtime credentials come exclusively from `IONOS_EMAIL` and `IONOS_PASSWORD` environment variables.

### 9. Module Organization (Deep Module)

`tools/email_tools.py` is a **deep module**: it encapsulates all IMAP/SMTP logic behind 6 simple function interfaces. The ToolExecutor, OrchestratorFactory, and YAML config resolver interact with it only through:
- `tool_definitions` (the list of OpenAI function definitions)
- Individual tool functions (`fetch_emails`, `send_email`, `reply_to_email`, `fetch_email_by_uid`, `list_folders`)
- No shared mutable state, no class instances needed

This makes the module trivially testable — mock `smtplib.SMTP` and `imaplib.IMAP4_SSL` at the module boundary.

## Testing Decisions

### What Makes a Good Test

- **Test external behavior, not implementation details.** Verify the From header format, Reply-To header presence, thread headers, and error messages — not how `_get_body()` walks MIME parts.
- **Mock at the protocol boundary.** Mock `smtplib.SMTP` and `imaplib.IMAP4_SSL` — these are well-defined Python standard library interfaces.
- **Test both paths of every branch.** Every gating condition (env vars set/unset, YAML flag true/false, overrides) is tested.
- **No real network calls.** All tests are offline.

### Modules Tested

| Module | Tests | Coverage |
|--------|-------|----------|
| `tools/email_tools.py` | `test_email_custom_sender.py` (8 tests) | From header formatting, Reply-To, backward compat |
| `core/factory.py` + `core/yaml_config.py` | `test_email_tools_availability.py` (5 tests) | Tool gating across REPL, API, and YAML paths |

### Prior Art

Email tests follow the same mocking pattern as web tool tests — patch the protocol library at the import boundary, verify the output string format, and assert on the mock's call arguments to verify correct parameter passing.

## Out of Scope (v1 / Current)

- **HTML email composition.** Only plain-text emails (`MIMEText`). No `text/html` parts, no rich formatting.
- **HTML email reading.** `_get_body()` extracts `text/plain` only. HTML-only emails return empty body. Multipart/alternative emails with both parts correctly extract the plain-text version.
- **Attachments.** Uploading or downloading email attachments is not supported. Attachment parts are skipped during body extraction.
- **Search/filter beyond folder selection.** `read_emails` fetches the most recent N emails from a folder. No date-range filtering, no sender/subject search on the server side.
- **Email deletion.** No `delete_email` tool. No movement between folders.
- **Draft management.** No draft saving, no scheduled send.
- **Non-IONOS provider testing.** Tested only against IONOS IMAP/SMTP. Gmail OAuth, Microsoft 365 OAuth, and other provider-specific auth flows are not tested.
- **Async email.** All operations are synchronous. No `asyncio` or `trio` integration.
- **Multi-account support.** Only one set of credentials (`IONOS_EMAIL` / `IONOS_PASSWORD`) is supported per Orchestrator instance. Multi-tenant deployments share the same email account.

## Roadmap

### v1.1 — Quality of Life
| Feature | Rationale |
|---------|-----------|
| HTML body extraction fallback | When no `text/plain` part exists, strip HTML tags from `text/html` |
| `search_emails` tool | Server-side IMAP SEARCH by sender, subject, date range |
| `move_email` tool | Move an email between folders (archive, label) |
| `mark_read` tool | Mark specific emails as read/seen |

### v2 — Production Hardening
| Feature | Rationale |
|---------|-----------|
| Multi-provider auth | Gmail OAuth2, Microsoft 365 OAuth2, generic app-password |
| Multi-account support | Per-tenant or per-user email credentials in multi-tenant deployments |
| Attachment download | `fetch_attachment` tool for .pdf, .docx, .png |
| HTML email composition | `send_email` with optional `html_body` parameter |
| Rate limiting | Prevent the agent from sending >N emails per turn or per minute |
| Outbox confirmation | Two-step send: draft → user confirmation → send |

### v3 — Agentic Email
| Feature | Rationale |
|---------|-----------|
| Email triage agent | Agent processes inbox, classifies, drafts replies, queues for user approval |
| Email → LTM pipeline | Ingest important emails as LTM memory entries for future retrieval |
| Scheduled/triggered sends | Time-based or event-based email dispatch (e.g., "follow up in 3 days if no reply") |
| Template system | User-defined email templates the agent can fill and send |

## Further Notes

- The email stack was originally built for an earlier deployment but designed to be provider-agnostic. The `IONOS_` prefix in environment variables is historical — the tools work with any IMAP/SMTP provider that supports TLS.
- The `custom_sender` parameter in `send_email` exists for backward compatibility. New code should use `from_name` + `from_email` instead.
- The `email` section in `config.yaml` has `address` and `password` fields that are **not read at runtime** — they exist as documentation anchors. Runtime credentials come from environment variables only. This design decision prevents accidental credential leakage through config file commits.
- The Telegram bot entry point inherits email tools through the API path. There is no Telegram-specific email code — the bot's `api_base` points to the AgeMem API server, which resolves tools via `resolve_tool_list`.
- The lazy-load pattern in `tools/__init__.py` ensures that `imaplib` and `smtplib` are not imported until a tool is actually called, keeping the import surface minimal for deployments that don't use email.
