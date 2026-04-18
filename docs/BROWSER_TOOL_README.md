# Browser Automation Tools — Design & Implementation

> **Purpose:** Enable agents to browse the web, interact with pages, read content, and automate multi-step workflows.

---

## Overview

AgeMem provides a comprehensive browser automation toolkit built on Playwright with CDP (Chrome DevTools Protocol) support. The toolkit enables agents to:

- Navigate to URLs and capture screenshots
- Click elements at specific coordinates
- Scroll pages to read long content
- Type text and press keys
- Extract text content from pages
- Maintain session state across multiple operations

---

## What We Built

### Tool Suite

| Tool | Purpose | Key Parameters |
|------|---------|----------------|
| `browser_navigate` | Navigate to URL, capture screenshot | `url`, `use_cdp`, `keep_session` |
| `browser_click` | Click at pixel coordinates | `x`, `y`, `button`, `double` |
| `browser_scroll` | Scroll page up/down | `direction`, `amount` |
| `browser_type` | Type text into focused element | `text`, `clear_first` |
| `browser_press` | Press keyboard key | `key` |
| `browser_read_page` | Extract text content | `selector`, `max_length` |
| `browser_screenshot` | Capture current page state | `full_page` |
| `browser_close` | Close browser session | — |

### Operating Modes

| Mode | Description | Use Case |
|------|-------------|----------|
| **Fresh Browser** | Launches isolated Chromium | Public pages, testing, one-off screenshots |
| **CDP Mode** | Connects to external Chrome | Authenticated sessions, multi-step workflows |
| **Session Persistence** | Keeps browser open across calls | Complex automation requiring state |

---

## What Problem We Solved

### 1. Missing Tool Handler Bug

**Problem:** `browser_navigate` was defined in `tool_definitions` but had no handler in `ToolExecutor.execute()`, causing "Unknown tool" errors.

**Solution:** Added `_execute_browser_navigate()` handler and dispatch branch in `agents/tool_executor.py`.

### 2. No Interactive Browser Tools

**Problem:** The original tool could only navigate and screenshot. Agents couldn't scroll, click, type, or read content.

**Solution:** Implemented 7 new tools in `tools/browser_tools.py` with full Playwright integration.

### 3. No Session Persistence

**Problem:** Each tool call created a new browser instance, losing all state. Multi-step workflows were impossible.

**Solution:** Implemented `BrowserSession` singleton class with CDP-first session management. Added `keep_session` parameter to `browser_navigate`.

### 4. Authenticated Access

**Problem:** Fresh browser instances have no cookies or login state. Can't access protected pages.

**Solution:** CDP mode connects to your already-running Chrome with all sessions intact. Log in once, use everywhere.

---

## Architecture Decisions

### Decision 1: Singleton BrowserSession

**Choice:** Use a singleton `BrowserSession` class rather than per-call browser instances.

**Rationale:**
- Enables session persistence across tool calls
- Works with CDP mode (external browser keeps state)
- Clean lifecycle management

**Trade-off:** Event loop isolation can break the singleton in certain contexts. CDP mode is the recommended approach for reliable persistence.

### Decision 2: CDP-First for Multi-Step Workflows

**Choice:** Recommend CDP mode for any multi-step automation.

**Rationale:**
- External Chrome maintains all state (cookies, localStorage, logins)
- No event loop isolation issues
- User can see what's happening in their browser
- Survives tool call boundaries

**Implementation:**
```python
# Recommended pattern
session = BrowserSession.get_instance()
page = await session.get_page(use_cdp=True)
# All operations in same async context
await page.goto(url)
await page.mouse.click(x, y)
content = await page.evaluate("() => document.body.innerText")
```

### Decision 3: Simple Text Extraction Over Accessibility Tree

**Choice:** Use `page.evaluate()` with DOM traversal instead of MolmoWeb's bid-based accessibility tree extraction.

**Rationale:**
- 80% of the value for 20% of the complexity
- No need for element marking/unmarking
- No CDP-specific features required
- Faster implementation

**Trade-off:** Less precise element targeting. Can be added later if needed.

### Decision 4: Security-First URL Validation

**Choice:** Inherit security model from `fetch_url` tool.

**Features:**
- HTTPS only
- Context validation (URL must appear in conversation)
- Homograph attack detection
- Internal IP blocking (SSRF prevention)
- DNS rebinding protection

---

## How the System Works

### Tool Registration Flow

```
Agent Request
    ↓
Orchestrator receives tool_call
    ↓
ToolExecutor.execute() dispatches by name
    ↓
Handler calls browser_*_tool() sync wrapper
    ↓
Wrapper handles async/sync complexity
    ↓
BrowserSession.get_instance() provides page
    ↓
Playwright executes browser action
    ↓
Result returned to agent
```

### CDP Mode Flow

```
Agent calls browser_navigate(use_cdp=True)
    ↓
URL validation (security checks)
    ↓
BrowserSession connects to localhost:9222
    ↓
Reuses existing browser context (your logins!)
    ↓
Opens new page/tab
    ↓
Navigates and captures screenshot
    ↓
Page stays open (keep_session=True) or closes
    ↓
Browser keeps running
```

### Session Persistence Model

```
┌─────────────────────────────────────────────────────┐
│                  Chrome Browser                      │
│  (running with --remote-debugging-port=9222)        │
│                                                      │
│  ┌──────────────┐  ┌──────────────┐                 │
│  │ Context 1    │  │ Context 2    │                 │
│  │ (your tabs)  │  │ (agent tabs) │                 │
│  │              │  │              │                 │
│  │ gmail.com    │  │ linkedin.com │ ← Agent page   │
│  │ twitter.com  │  │              │                 │
│  └──────────────┘  └──────────────┘                 │
│                                                      │
│  Cookies, localStorage, logins preserved            │
└─────────────────────────────────────────────────────┘
          ↑
          │ CDP Connection
          │
┌─────────────────────────────────────────────────────┐
│              BrowserSession (singleton)              │
│                                                      │
│  - Manages connection to Chrome                      │
│  - Provides Page objects to tools                    │
│  - Handles lifecycle (open/close)                    │
└─────────────────────────────────────────────────────┘
```

---

## How Agents Use the Tools

### Pattern 1: Simple Screenshot

For one-off screenshots of public pages:

```
agent: "Take a screenshot of example.com"
  ↓
tool: browser_navigate(url="https://example.com", use_cdp=False)
  ↓
result: "Screenshot saved to screenshots/browser_navigate_123.png"
```

### Pattern 2: Authenticated Access

For pages requiring login:

```
agent: "Check my LinkedIn notifications"
  ↓
tool: browser_navigate(url="https://linkedin.com/notifications", use_cdp=True)
  ↓
result: Screenshot shows logged-in view
```

### Pattern 3: Multi-Step Workflow

For complex automation (reading posts, filling forms):

```
agent: "Read the top 3 posts on my LinkedIn feed and summarize them"
  ↓
step 1: browser_navigate(url="https://linkedin.com/feed", use_cdp=True, keep_session=True)
step 2: browser_read_page(max_length=5000)
step 3: browser_scroll(direction="down", amount=500)
step 4: browser_read_page(max_length=5000)
step 5: browser_close()
  ↓
agent processes content and provides summary
```

### Pattern 4: Form Interaction

For filling and submitting forms:

```
agent: "Post a comment on this article"
  ↓
step 1: browser_navigate(url="...", use_cdp=True, keep_session=True)
step 2: browser_read_page()  # Find comment box location
step 3: browser_click(x=640, y=800)  # Click comment field
step 4: browser_type(text="Great article!", clear_first=False)
step 5: browser_press(key="Enter")  # Submit
step 6: browser_screenshot()  # Verify posted
step 7: browser_close()
```

---

## Agent Decision Tree

When an agent needs to interact with web content:

```
Does the page require login?
├── YES → Use CDP mode (use_cdp=True)
│         └── Is Chrome running with --remote-debugging-port=9222?
│             ├── YES → Proceed
│             └── NO → Tell user to start Chrome or use fresh browser
│
└── NO → Use fresh browser (default)
          └── Single screenshot? → browser_navigate(keep_session=False)
          └── Multi-step? → browser_navigate(keep_session=True)
                            or use CDP mode
```

---

## Configuration

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `BROWSER_CDP_ENDPOINT` | `http://localhost:9222` | CDP endpoint URL |
| `BROWSER_CONNECT_OVER_CDP` | `false` | Auto-enable CDP for all calls |
| `FETCH_ONLY_MENTIONED_URLS` | `true` | Require URLs from conversation context |

### Starting Chrome with CDP

```bash
# Headless (for servers/background)
google-chrome \
    --remote-debugging-port=9222 \
    --headless=new \
    --user-data-dir="/tmp/chrome-cdp"

# With your profile (preserves logins)
google-chrome \
    --remote-debugging-port=9222 \
    --user-data-dir="$HOME/.config/google-chrome" \
    --profile-directory="Default"

# Verify connection
curl http://localhost:9222/json/version
```

---

## API Reference

### browser_navigate

```python
browser_navigate_tool(
    url: str,                    # HTTPS URL to navigate to
    action: str = "navigate",    # Filename descriptor
    full_page: bool = True,      # Full page vs viewport
    wait_ms: int = 1000,         # Additional wait after load
    wait_until: str = "networkidle",  # "domcontentloaded" for JS-heavy sites
    use_cdp: bool = False,       # Connect to external Chrome
    keep_session: bool = False,  # Keep browser open for subsequent tools
    output_dir: str = "screenshots",
) -> str  # Path to screenshot or error
```

### browser_click

```python
browser_click_tool(
    x: int,                      # X coordinate (pixels from left)
    y: int,                      # Y coordinate (pixels from top)
    button: str = "left",        # "left", "right", "middle"
    double: bool = False,        # Double-click
) -> str  # Success message or error
```

### browser_scroll

```python
browser_scroll_tool(
    direction: str = "down",     # "up" or "down"
    amount: int = 500,           # Pixels to scroll
) -> str  # Scroll position info or error
```

### browser_type

```python
browser_type_tool(
    text: str,                   # Text to type
    clear_first: bool = False,   # Clear existing content
) -> str  # Success message or error
```

### browser_press

```python
browser_press_tool(
    key: str,                    # Key name: "Enter", "Escape", "Tab", "Control+a", etc.
) -> str  # Success message or error
```

### browser_read_page

```python
browser_read_page_tool(
    selector: str = None,        # CSS selector for specific element
    max_length: int = 10000,     # Max characters (100-50000)
) -> str  # Page text content or error
```

### browser_screenshot

```python
browser_screenshot_tool(
    full_page: bool = True,      # Full page vs viewport
    output_dir: str = "screenshots",
) -> str  # Path to screenshot or error
```

### browser_close

```python
browser_close_tool() -> str  # Success message
```

---

## Security Considerations

### CDP Mode Warnings

⚠️ **Never expose port 9222 to a network.** Remote debugging gives full browser control.

✅ **Safe:** localhost only
❌ **Unsafe:** `--remote-debugging-address=0.0.0.0`

### URL Context Validation

By default, tools only access URLs that appeared in:
- `web_search` results
- User messages
- Previous tool outputs

This prevents arbitrary browsing to unknown/malicious URLs.

---

## Troubleshooting

| Problem | Cause | Solution |
|---------|-------|----------|
| "Could not connect to browser at..." | CDP not running | Start Chrome with `--remote-debugging-port=9222` |
| "URL not found in conversation context" | Security validation | Run `web_search` first or mention URL in message |
| Timeout on JS-heavy sites | `networkidle` wait | Use `wait_until="domcontentloaded"` |
| Screenshot shows login page | Not logged in | Use CDP mode with your Chrome profile |
| "No active browser page" | Session lost | Use CDP mode or keep_session=True |
| Multi-step workflow loses state | Event loop isolation | Use CDP mode or run in single async context |

---

## Implementation Notes

### Files

| File | Purpose |
|------|---------|
| `tools/web_tools.py` | `browser_navigate` tool definition and implementation |
| `tools/browser_tools.py` | `BrowserSession` class + 7 interactive tools |
| `agents/tool_executor.py` | Tool dispatch handlers |
| `tools/__init__.py` | Module exports |
| `core/factory.py` | Tool assembly for orchestrator |

### Dependencies

- `playwright` — Browser automation
- `httpx` — HTTP client for URL validation
- `beautifulsoup4` — HTML parsing (inherited from web_tools)

### Screenshot Storage

- Directory: `screenshots/` (auto-created)
- Format: `browser_{action}_{timestamp}.png`

---

## Tested Scenarios

| Scenario | Mode | Result |
|----------|------|--------|
| Basic navigation | Fresh | ✅ Works |
| Basic navigation | CDP | ✅ Works |
| Multi-step: navigate → scroll → read | CDP | ✅ Works |
| Multi-step: navigate → click → type | CDP | ✅ Works |
| LinkedIn homepage | CDP | ✅ Works |
| Authenticated pages | CDP + profile | ✅ Works (requires logged-in Chrome) |

---

## Reference: MolmoWeb

The browser automation toolkit was inspired by [MolmoWeb](https://github.com/allenai/molmoweb) from AllenAI, which demonstrates:

- Full browser agent with multimodal understanding
- Accessibility tree extraction for precise element targeting
- Element marking with `bid` attributes
- Action execution via CDP

We simplified the approach for our use case, trading some precision for implementation simplicity.

---

*Last updated: 2026-03-24*