# Browser CDP (Chrome DevTools Protocol) Support

The `browser_navigate` tool now supports connecting to an **existing browser instance** via CDP, preserving your logged-in sessions, cookies, and saved passwords.

---

## Quick Start

### 1. Launch your browser with remote debugging

**Chrome / Chromium:**
```bash
google-chrome --remote-debugging-port=9222 --no-first-run
# or
chromium --remote-debugging-port=9222
```

**With your actual profile** (so sessions/passwords are loaded):
```bash
google-chrome \
  --remote-debugging-port=9222 \
  --user-data-dir="$HOME/.config/google-chrome" \
  --profile-directory="Default"
```

### 2. Use the browser tool with CDP

**Option A: Environment variable (auto-enabled)**
```bash
export BROWSER_CDP_ENDPOINT=http://localhost:9222
export BROWSER_CONNECT_OVER_CDP=true
```

**Option B: Per-call via parameter**
```python
browser_navigate_tool(
    url="https://x.com",
    action="check_notifications",
    use_cdp=True  # Connects to http://localhost:9222 by default
)
```

**Option C: Custom CDP endpoint**
```python
browser_navigate(
    url="https://x.com",
    action="check_notifications",
    use_cdp=True,
    cdp_endpoint="http://localhost:9223"  # Custom port
)
```

---

## How It Works

| Feature | Fresh Browser | CDP Mode (Your Browser) |
|---------|--------------|------------------------|
| Launch method | `pw.chromium.launch()` | `pw.chromium.connect_over_cdp()` |
| Cookies/sessions | Empty | All present from your profile |
| Saved passwords | None | Available |
| On script end | Browser closes | Your browser stays open |
| `browser.close()` | Safe | Kills your browser — **avoid** |

---

## Security Note

The `--remote-debugging-port` gives **any local process** full control of your browser. Only use it on your own machine and close the port when done — **never expose port 9222 to a network**.

---

## Verify CDP is Working

```bash
curl http://localhost:9222/json/version
```

If it returns JSON with browser info, you're connected and ready.

---

## Example: Screenshot with Your Logged-In Session

```python
from tools import browser_navigate_tool, register_conversation_urls

# Register URL in conversation context
register_conversation_urls("https://github.com/notifications")

# Capture screenshot using your logged-in browser
result = browser_navigate_tool(
    url="https://github.com/notifications",
    action="check_github_notifications",
    use_cdp=True,
    full_page=True
)
print(result)
# Output: Successfully captured screenshot of https://github.com/notifications (CDP mode - used your logged-in browser)
#         Saved to: screenshots/browser_check_github_notifications_12345.png
```
