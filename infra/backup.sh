#!/bin/bash
# infra/backup.sh — Backup AgeMem persistent data
#
# Run as root or agemem user.
# Schedule via cron: 0 3 * * * /opt/agemem/infra/backup.sh
#
# For off-server storage, add rclone/scp at the end.

set -euo pipefail

AGEMEM_DATA="${AGEMEM_DATA:-/data/agemem}"
BACKUP_DIR="$AGEMEM_DATA/backups"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
RETENTION_DAYS=30

mkdir -p "$BACKUP_DIR"

echo "[$(date)] Starting backup..."

# ── Backup LTM SQLite (zero-downtime via .backup command) ──────────────────
LTM_DB="$AGEMEM_DATA/agent_memory/ltm_semantic.db"
if [ -f "$LTM_DB" ]; then
    sqlite3 "$LTM_DB" ".backup '$BACKUP_DIR/ltm_semantic_$TIMESTAMP.db'"
    echo "  SQLite backup OK ($(du -h "$BACKUP_DIR/ltm_semantic_$TIMESTAMP.db" | cut -f1))"
fi

# ── Backup JSON stores ────────────────────────────────────────────────────
tar czf "$BACKUP_DIR/agent_memory_$TIMESTAMP.tar.gz" \
    -C "$AGEMEM_DATA" \
    agent_memory/ltm_store.json \
    agent_memory/stm_context.json \
    2>/dev/null || true

echo "  JSON backup OK ($(du -h "$BACKUP_DIR/agent_memory_$TIMESTAMP.tar.gz" | cut -f1))"

# ── Backup tenant configs ─────────────────────────────────────────────────
if [ -d "/opt/agemem/tenants" ]; then
    tar czf "$BACKUP_DIR/tenants_$TIMESTAMP.tar.gz" \
        -C /opt/agemem tenants/ 2>/dev/null || true
    echo "  Tenants backup OK"
fi

# ── Clean old backups ─────────────────────────────────────────────────────
DELETED=$(find "$BACKUP_DIR" -name "*.db" -o -name "*.tar.gz" | sort | head -n -$((RETENTION_DAYS * 2)) 2>/dev/null || true)
if [ -n "$DELETED" ]; then
    echo "$DELETED" | while read -r f; do rm -f "$f"; done
    echo "  Cleaned $(echo "$DELETED" | wc -l) old backups"
fi

echo "[$(date)] Backup complete."

# ── Optional: off-server copy ─────────────────────────────────────────────
# Uncomment and configure:
# rclone copy "$BACKUP_DIR" hetzner-storage:agemem-backups/
