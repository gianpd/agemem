#!/bin/bash
# Start Chrome with remote debugging for AgeMem browser tool
# Uses a dedicated debug profile while optionally preserving cookies and sessions

set -e

CHROME_BIN="/opt/google/chrome/chrome"
MAIN_USER_DATA_DIR="$HOME/.config/google-chrome"
DEBUG_USER_DATA_DIR="${MAIN_USER_DATA_DIR}-debug"
DEBUG_PORT="9222"
LOCKFILE="/tmp/agemem-chrome-debug.lock"

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

log_info() {
    echo -e "${GREEN}[INFO]${NC} $1"
}

log_warn() {
    echo -e "${YELLOW}[WARN]${NC} $1"
}

log_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

log_step() {
    echo -e "${BLUE}[STEP]${NC} $1"
}

# Show usage
usage() {
    cat << 'EOF'
Usage: start-chrome-debug.sh [OPTIONS]

Start Chrome with remote debugging enabled for the AgeMem browser tool.

OPTIONS:
    --sync              Copy cookies, sessions, and login data from main profile
                        before starting (keeps your logged-in sessions)
    --fresh             Use a completely fresh debug profile (no cookies/sessions)
    --reset             Delete and recreate the debug profile
    --status            Check if Chrome is running with remote debugging
    --stop              Stop the Chrome debug instance
    -h, --help          Show this help message

EXAMPLES:
    # Start with your existing sessions and cookies
    ./start-chrome-debug.sh --sync

    # Start fresh (no cookies, need to log in again)
    ./start-chrome-debug.sh --fresh

    # Reset and sync (clean slate with your logins)
    ./start-chrome-debug.sh --reset --sync

NOTE:
    Chrome requires a non-default user data directory for remote debugging.
    This script uses: ~/.config/google-chrome-debug
    Your main Chrome profile at ~/.config/google-chrome is never modified.

EOF
}

# Check if Chrome is already running with remote debugging
is_chrome_ready() {
    if command -v curl &> /dev/null; then
        curl -s --max-time 2 "http://localhost:${DEBUG_PORT}/json/version" > /dev/null 2>&1
    else
        ss -tlnp 2>/dev/null | grep -q ":${DEBUG_PORT} " || \
        netstat -tlnp 2>/dev/null | grep -q ":${DEBUG_PORT} " || \
        (cat /proc/net/tcp 2>/dev/null | awk '{print $2}' | grep -q "$(printf '%04X' $DEBUG_PORT)")
    fi
}

# Check if any Chrome process is running
check_chrome_running() {
    pgrep -x "chrome" > /dev/null 2>&1
}

# Get the command line of the main Chrome process
get_chrome_cmdline() {
    local pid
    pid=$(pgrep -x "chrome" | head -1)
    if [ -n "$pid" ] && [ -f "/proc/$pid/cmdline" ]; then
        tr '\0' ' ' < "/proc/$pid/cmdline"
    fi
}

# Kill existing Chrome processes
kill_existing_chrome() {
    log_warn "Stopping existing Chrome processes..."
    killall -9 chrome 2>/dev/null || true
    sleep 2
    if check_chrome_running; then
        log_error "Failed to kill Chrome. Try: killall -9 chrome"
        return 1
    fi
    log_info "Chrome stopped"
}

# Copy important profile data from main profile to debug profile
sync_profile_data() {
    log_step "Syncing profile data from main Chrome profile..."

    if [ ! -d "$MAIN_USER_DATA_DIR" ]; then
        log_warn "Main profile not found at $MAIN_USER_DATA_DIR"
        log_info "Creating fresh debug profile..."
        return 0
    fi

    # Ensure debug directory exists
    mkdir -p "$DEBUG_USER_DATA_DIR"

    # Files to copy for preserving sessions and cookies
    local files_to_copy=(
        "Cookies"
        "Cookies-journal"
        "Login Data"
        "Login Data-journal"
        "Local State"
        "Preferences"
    )

    # Copy key files
    for file in "${files_to_copy[@]}"; do
        if [ -f "$MAIN_USER_DATA_DIR/$file" ]; then
            cp -p "$MAIN_USER_DATA_DIR/$file" "$DEBUG_USER_DATA_DIR/$file" 2>/dev/null && \
                log_info "  ✓ Copied: $file" || \
                log_warn "  ✗ Failed to copy: $file"
        fi
    done

    # Copy extension settings (optional, for keeping extension states)
    if [ -d "$MAIN_USER_DATA_DIR/Local Extension Settings" ]; then
        mkdir -p "$DEBUG_USER_DATA_DIR/Local Extension Settings"
        cp -r "$MAIN_USER_DATA_DIR/Local Extension Settings"/* "$DEBUG_USER_DATA_DIR/Local Extension Settings/" 2>/dev/null || true
    fi

    # Copy IndexedDB (some sites store sessions here)
    if [ -d "$MAIN_USER_DATA_DIR/IndexedDB" ]; then
        mkdir -p "$DEBUG_USER_DATA_DIR/IndexedDB"
        cp -r "$MAIN_USER_DATA_DIR/IndexedDB"/* "$DEBUG_USER_DATA_DIR/IndexedDB/" 2>/dev/null || true
    fi

    log_info "Profile sync complete!"
    echo ""
}

# Reset the debug profile
reset_profile() {
    log_step "Resetting debug profile..."
    if [ -d "$DEBUG_USER_DATA_DIR" ]; then
        rm -rf "$DEBUG_USER_DATA_DIR"
        log_info "Debug profile deleted"
    fi
    mkdir -p "$DEBUG_USER_DATA_DIR"
    log_info "Fresh debug profile created"
}

# Start Chrome with remote debugging
start_chrome() {
    log_step "Starting Chrome with remote debugging..."
    log_info "Debug port: ${DEBUG_PORT}"
    log_info "Profile: ${DEBUG_USER_DATA_DIR}"

    # Ensure the debug directory exists
    mkdir -p "$DEBUG_USER_DATA_DIR"

    # Start Chrome in the background
    "$CHROME_BIN" \
        --remote-debugging-port="$DEBUG_PORT" \
        --user-data-dir="$DEBUG_USER_DATA_DIR" \
        --no-first-run \
        > /tmp/agemem-chrome.log 2>&1 &

    CHROME_PID=$!
    log_info "Chrome started with PID: $CHROME_PID"

    # Save PID to lockfile
    echo "$CHROME_PID" > "$LOCKFILE"

    # Wait for Chrome to be ready
    log_info "Waiting for Chrome to initialize..."
    local retries=0
    local max_retries=30

    while [ $retries -lt $max_retries ]; do
        if is_chrome_ready; then
            echo ""
            log_info "Chrome is ready!"
            return 0
        fi
        sleep 1
        retries=$((retries + 1))
        printf "."
    done
    echo ""

    log_error "Chrome did not start within ${max_retries} seconds"
    log_error "Check logs: /tmp/agemem-chrome.log"
    if [ -f /tmp/agemem-chrome.log ]; then
        tail -20 /tmp/agemem-chrome.log
    fi
    return 1
}

# Check status
check_status() {
    echo "=== AgeMem Chrome Debug Status ==="
    echo ""

    if is_chrome_ready; then
        log_info "Chrome is running with remote debugging on port ${DEBUG_PORT}"

        # Get debug info
        if command -v curl &> /dev/null; then
            local version
            version=$(curl -s "http://localhost:${DEBUG_PORT}/json/version" 2>/dev/null | grep -o '"Browser":[^,]*' | cut -d'"' -f4)
            [ -n "$version" ] && log_info "Browser version: $version"
        fi

        # Check profile
        if [ -d "$DEBUG_USER_DATA_DIR" ]; then
            local size
            size=$(du -sh "$DEBUG_USER_DATA_DIR" 2>/dev/null | cut -f1)
            log_info "Debug profile size: $size"
        fi

        log_info "Browser tool is ready to use!"
        return 0
    else
        log_warn "Chrome is NOT running with remote debugging"

        if check_chrome_running; then
            log_warn "Chrome is running but without remote debugging port"
            log_info "Run with --stop then start again to enable debugging"
        fi

        return 1
    fi
}

# Main logic
main() {
    local do_sync=false
    local do_fresh=false
    local do_reset=false
    local do_status=false
    local do_stop=false

    # Parse arguments
    while [[ $# -gt 0 ]]; do
        case $1 in
            --sync)
                do_sync=true
                shift
                ;;
            --fresh)
                do_fresh=true
                shift
                ;;
            --reset)
                do_reset=true
                shift
                ;;
            --status)
                do_status=true
                shift
                ;;
            --stop)
                do_stop=true
                shift
                ;;
            -h|--help)
                usage
                exit 0
                ;;
            *)
                log_error "Unknown option: $1"
                usage
                exit 1
                ;;
        esac
    done

    # Handle status check
    if [ "$do_status" = true ]; then
        check_status
        exit $?
    fi

    # Handle stop
    if [ "$do_stop" = true ]; then
        kill_existing_chrome
        exit 0
    fi

    echo "=== AgeMem Chrome Debug Launcher ==="
    echo ""

    # Check if Chrome binary exists
    if [ ! -x "$CHROME_BIN" ]; then
        CHROME_BIN=$(which google-chrome 2>/dev/null || which chromium 2>/dev/null || which chromium-browser 2>/dev/null || true)
        if [ -z "$CHROME_BIN" ]; then
            log_error "Chrome not found. Please install Google Chrome."
            exit 1
        fi
        log_info "Found Chrome at: $CHROME_BIN"
    fi

    # Check if already running
    if is_chrome_ready; then
        log_info "Chrome with remote debugging is already running!"
        check_status
        exit 0
    fi

    # Stop any existing Chrome
    if check_chrome_running; then
        kill_existing_chrome
    fi

    # Reset profile if requested
    if [ "$do_reset" = true ]; then
        reset_profile
    fi

    # Ensure debug directory exists
    mkdir -p "$DEBUG_USER_DATA_DIR"

    # Sync profile data if requested
    if [ "$do_sync" = true ]; then
        sync_profile_data
    elif [ "$do_fresh" = true ]; then
        log_info "Using fresh profile (no cookies/sessions will be preserved)"
    elif [ -d "$MAIN_USER_DATA_DIR" ]; then
        # Default: ask if main profile exists
        echo ""
        log_info "Your main Chrome profile exists with saved sessions."
        log_info "Options:"
        echo "  1) Sync cookies/sessions from main profile (keeps you logged in)"
        echo "  2) Start fresh (you'll need to log in again)"
        echo ""
        read -p "Choose option [1/2, default=1]: " choice
        echo ""
        case "$choice" in
            2)
                log_info "Starting with fresh profile..."
                ;;
            *)
                do_sync=true
                sync_profile_data
                ;;
        esac
    fi

    # Start Chrome
    if start_chrome; then
        echo ""
        log_info "✓ Chrome is ready for AgeMem browser tool!"
        log_info "  Debug URL: http://localhost:${DEBUG_PORT}"
        log_info "  Profile:   ${DEBUG_USER_DATA_DIR}"
        echo ""
        log_info "You can now use the browser tool in your Python code:"
        echo "  from tools.browser_tool import browser_navigate, browser_screenshot"
        echo ""
    else
        exit 1
    fi
}

# Handle cleanup on exit
cleanup() {
    rm -f "$LOCKFILE"
}
trap cleanup EXIT

main "$@"
