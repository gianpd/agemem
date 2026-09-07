#!/bin/bash
# infra/deploy.sh — First-time deployment of AgeMem to a Hetzner VM
#
# Run as root on a fresh Ubuntu 24.04 VM.
# Usage:
#   scp infra/deploy.sh root@<server-ip>:/root/
#   ssh root@<server-ip> bash deploy.sh

set -euo pipefail

DOMAIN="${1:-}"
if [ -z "$DOMAIN" ]; then
    echo "Usage: $0 <your-domain.com>"
    echo "Example: $0 api.example.com"
    exit 1
fi

AGEMEM_HOME="/opt/agemem"
AGEMEM_DATA="/data/agemem"
AGEMEM_LOGS="/var/log/agemem"
AGEMEM_USER="agemem"
REPO_URL="${AGEMEM_REPO_URL:-https://github.com/your-org/agemem.git}"

echo "============================================"
echo " AgeMem Deployment — $DOMAIN"
echo "============================================"

# ── 1. System Setup ───────────────────────────────────────────────────────
echo ">>> [1/8] Updating system packages..."
apt update && apt upgrade -y

echo ">>> [2/8] Installing dependencies..."
apt install -y \
    python3.12 python3.12-venv python3-pip git curl \
    nginx certbot python3-certbot-nginx ufw

# ── 2. User & Directories ─────────────────────────────────────────────────
echo ">>> [3/8] Creating agemem user and directories..."

if ! id "$AGEMEM_USER" &>/dev/null; then
    useradd -m -s /bin/bash -r "$AGEMEM_USER"
fi

mkdir -p "$AGEMEM_HOME" "$AGEMEM_DATA" "$AGEMEM_LOGS"
mkdir -p "$AGEMEM_DATA/agent_memory" "$AGEMEM_DATA/models" "$AGEMEM_DATA/backups"
chown -R "$AGEMEM_USER:$AGEMEM_USER" "$AGEMEM_HOME" "$AGEMEM_DATA" "$AGEMEM_LOGS"

# ── 3. Install uv ─────────────────────────────────────────────────────────
echo ">>> [4/8] Installing uv package manager..."

if ! sudo -u "$AGEMEM_USER" bash -c 'command -v uv' &>/dev/null; then
    sudo -u "$AGEMEM_USER" bash -c 'curl -LsSf https://astral.sh/uv/install.sh | sh'
fi
UV_BIN="/home/$AGEMEM_USER/.cargo/bin/uv"

# Copy uv to system path — needed because systemd ProtectHome=yes hides /home
cp "$UV_BIN" /usr/local/bin/uv
chmod 755 /usr/local/bin/uv

# ── 4. Clone & Install Application ────────────────────────────────────────
echo ">>> [5/8] Deploying application..."

if [ -d "$AGEMEM_HOME/.git" ]; then
    echo "Repository exists — pulling latest..."
    sudo -u "$AGEMEM_USER" bash -c "cd $AGEMEM_HOME && git pull origin main"
else
    sudo -u "$AGEMEM_USER" bash -c "git clone '$REPO_URL' '$AGEMEM_HOME'"
fi

sudo -u "$AGEMEM_USER" bash -c "cd $AGEMEM_HOME && $UV_BIN sync"

# ── 5. Create config if missing ───────────────────────────────────────────
echo ">>> [6/8] Checking configuration..."

if [ ! -f "$AGEMEM_HOME/.env" ]; then
    echo "WARNING: $AGEMEM_HOME/.env not found."
    echo "Create it with your API keys before starting the service:"
    echo ""
    echo "  cat > $AGEMEM_HOME/.env << 'EOF'"
    echo "  API_KEY=sk-or-v1-..."
    echo "  OPENROUTER_API_KEY=sk-or-v1-..."
    echo "  ENABLE_SEMANTIC_SEARCH=true"
    echo "  HF_HOME=$AGEMEM_DATA/models"
    echo "  EOF"
    echo ""
    echo "  chown $AGEMEM_USER:$AGEMEM_USER $AGEMEM_HOME/.env"
    echo "  chmod 600 $AGEMEM_HOME/.env"
fi

# ── 6. Pre-warm embedding model ───────────────────────────────────────────
echo ">>> [7/8] Pre-warming embedding model (may take a few minutes)..."

if [ -f "$AGEMEM_HOME/.env" ]; then
    export $(grep -v '^#' "$AGEMEM_HOME/.env" | xargs)
fi
export HF_HOME="${HF_HOME:-$AGEMEM_DATA/models}"

sudo -u "$AGEMEM_USER" bash -c "
    export HF_HOME='$HF_HOME'
    cd $AGEMEM_HOME
    $UV_BIN run python -c \"
from sentence_transformers import SentenceTransformer
m = SentenceTransformer('Qwen/Qwen3-Embedding-0.6B')
print('Model loaded OK. Dim:', m.get_sentence_embedding_dimension())
\"
"

# ── 7. Install systemd service ────────────────────────────────────────────
echo ">>> [8/8] Installing systemd service..."

cp "$AGEMEM_HOME/infra/agemem.service" /etc/systemd/system/agemem.service
systemctl daemon-reload
systemctl enable agemem

# ── 8. Firewall ───────────────────────────────────────────────────────────
echo ">>> Configuring firewall..."
ufw --force reset
ufw default deny incoming
ufw default allow outgoing
ufw allow 22/tcp
ufw allow 80/tcp
ufw allow 443/tcp
ufw --force enable

# ── 9. Nginx config ───────────────────────────────────────────────────────
echo ">>> Configuring nginx..."

sed "s/YOUR_DOMAIN/$DOMAIN/g" "$AGEMEM_HOME/infra/nginx.site" > /etc/nginx/sites-available/agemem
ln -sf /etc/nginx/sites-available/agemem /etc/nginx/sites-enabled/
rm -f /etc/nginx/sites-enabled/default

# ── 10. Start everything ──────────────────────────────────────────────────
echo ">>> Obtaining TLS certificate..."
certbot --nginx -d "$DOMAIN" --non-interactive --agree-tos --email "admin@$DOMAIN" || true

nginx -t && systemctl reload nginx
systemctl start agemem

echo ""
echo "============================================"
echo " Deployment complete!"
echo "============================================"
echo ""
echo " Health check:  curl https://$DOMAIN/health"
echo " Service:       systemctl status agemem"
echo " Logs:          journalctl -u agemem -f"
echo " Application:   $AGEMEM_HOME"
echo " Data:          $AGEMEM_DATA"
echo "----------------------------------------------------------"
echo ""
echo " Next steps:"
echo " 1. Create $AGEMEM_HOME/.env with API keys if not done"
echo " 2. Adjust $AGEMEM_HOME/config.yaml for production use"
echo " 3. Set up backup: $AGEMEM_HOME/infra/backup.sh"
echo ""
