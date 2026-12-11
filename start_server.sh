#!/bin/bash
# start_server.sh — Start/Stop the Agemem API server + UI
#
# Usage:
#   ./start_server.sh                      # uses config.yaml (or AGEMEM_CONFIG)
#   ./start_server.sh --config prod.yaml    # explicit config file
#   ./start_server.sh --reload              # dev mode with hot reload
#   ./start_server.sh stop                  # stop the server

set -e

cd "$(dirname "$0")"

# ── Parse --config flag ───────────────────────────────────────────────────────
CONFIG_ARG=""
RELOAD=false

while [[ $# -gt 0 ]]; do
    case "$1" in
        --config)
            CONFIG_ARG="$2"
            export AGEMEM_CONFIG="$2"
            shift 2
            ;;
        --reload)
            RELOAD=true
            shift
            ;;
        stop)
            # Stop command: kill any process on the configured port
            if [ -n "$AGEMEM_CONFIG" ] || [ -f "config.yaml" ]; then
                # Extract port from YAML config
                PORT=$(python3 -c "
import yaml, os, sys
p = os.getenv('AGEMEM_CONFIG', 'config.yaml')
try:
    c = yaml.safe_load(open(p)) or {}
    print(c.get('server', {}).get('port', 8010))
except: print(8010)
" 2>/dev/null || echo 8010)
            else
                PORT="${API_PORT:-8010}"
            fi
            PID=$(lsof -t -i:$PORT 2>/dev/null || true)
            if [ -n "$PID" ]; then
                kill $PID 2>/dev/null || true
                echo "Stopped Agemem API (PID $PID) on port $PORT"
            else
                echo "No process found on port $PORT"
            fi
            exit 0
            ;;
        *)
            echo "Usage: $0 [--config FILE] [--reload] [stop]"
            exit 1
            ;;
    esac
done

# ── Export API server settings from YAML ───────────────────────────────────────
# The Python app reads config.yaml directly via core.yaml_config,
# but we also export host/port for the uvicorn CLI reload mode.
if [ -n "$AGEMEM_CONFIG" ] || [ -f "config.yaml" ]; then
    eval $(python3 -c "
import yaml, os
p = os.getenv('AGEMEM_CONFIG', 'config.yaml')
try:
    c = yaml.safe_load(open(p)) or {}
    s = c.get('server', {})
    print(f'export API_HOST=\"{s.get(\"host\", \"0.0.0.0\")}\"')
    print(f'export API_PORT=\"{s.get(\"port\", 8010)}\"')
except:
    print('export API_HOST=\"0.0.0.0\"')
    print('export API_PORT=\"8010\"')
" 2>/dev/null)
fi

API_PORT="${API_PORT:-8010}"
API_HOST="${API_HOST:-0.0.0.0}"

echo "Starting Agemem API on http://localhost:$API_PORT"
echo "UI available at: http://localhost:$API_PORT/ui"
if [ -n "$AGEMEM_CONFIG" ]; then
    echo "Config: $AGEMEM_CONFIG"
fi

# ── Start server ───────────────────────────────────────────────────────────────
if [ "$RELOAD" = true ]; then
    uvicorn api.app:app --host "$API_HOST" --port "$API_PORT" --reload
else
    uv run python3 -m api.app
fi
