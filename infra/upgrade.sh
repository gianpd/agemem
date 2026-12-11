#!/bin/bash
# infra/upgrade.sh — Upgrade AgeMem in place with zero-config restart
#
# Usage:
#   ssh root@<server> bash /opt/agemem/infra/upgrade.sh
#   # or: sudo -u agemem bash /opt/agemem/infra/upgrade.sh

set -euo pipefail

AGEMEM_HOME="/opt/agemem"
UV_BIN="${UV_BIN:-/home/agemem/.cargo/bin/uv}"

# Detect user: commands that need agemem user use $AS_AGEMEM, root commands use $AS_ROOT
if [ "$(whoami)" = "agemem" ]; then
    AS_AGEMEM=""
    AS_ROOT="sudo"
else
    AS_AGEMEM="sudo -u agemem"
    AS_ROOT=""
fi

echo "=== AgeMem Upgrade ==="

cd "$AGEMEM_HOME"

echo ">>> Pulling latest code..."
git pull origin main

echo ">>> Installing dependencies..."
$AS_AGEMEM "$UV_BIN" sync

echo ">>> Verifying model loads..."
$AS_AGEMEM bash -c "
    cd $AGEMEM_HOME
    export HF_HOME=${HF_HOME:-/data/agemem/models}
    $UV_BIN run python -c \"from sentence_transformers import SentenceTransformer; print('model OK')\"
"

echo ">>> Restarting service..."
$AS_ROOT systemctl restart agemem

echo ">>> Health check..."
sleep 3
HTTP_CODE=$(curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:8010/health || echo "000")

if [ "$HTTP_CODE" = "200" ]; then
    echo ">>> Upgrade successful! Health check passed."
    curl -s http://127.0.0.1:8010/health | python3 -m json.tool
else
    echo ">>> WARNING: Health check returned HTTP $HTTP_CODE"
    echo ">>> Check: systemctl status agemem"
    echo ">>> Check: journalctl -u agemem --since '1 min ago'"
    echo ">>> Rollback: cd $AGEMEM_HOME && git checkout HEAD~1 && $UV_BIN sync && systemctl restart agemem"
    exit 1
fi
