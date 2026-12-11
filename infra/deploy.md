# AgeMem — Hetzner Deployment Strategy

## Architecture Overview

```
                         Hetzner VM (Ubuntu 24.04)
┌────────────────────────────────────────────────────────┐
│                                                         │
│  Internet ──► :443 ──► nginx (TLS) ──► :8010 uvicorn   │
│                      │                      │           │
│                      ├─ /ui (static)         │           │
│                      ├─ /api/v1/*           │           │
│                      └─ /health              │           │
│                                              │           │
│  systemd: agemem.service                     │           │
│  User: agemem (non-root)                     │           │
│                                              │           │
│  Dependencies:                                │           │
│  ├─ LLM API (OpenRouter) — external          │           │
│  ├─ Embedding model — local (~2 GB VRAM/RAM) │           │
│  ├─ uwot search — optional, localhost:8001   │           │
│  └─ agent_memory/ — SQLite + JSON on disk    │           │
│                                                         │
└────────────────────────────────────────────────────────┘
```

## 1. Server Sizing

**Recommended: Hetzner CX32** (~€13/mo)
- 4 vCPU (AMD EPYC or Intel Xeon)
- 8 GB RAM
- 80 GB NVMe SSD
- Ubuntu 24.04 LTS

**Why this size:**
- The Qwen3-Embedding-0.6B model loads ~2 GB into RAM
- Python + sentence-transformers + uvicorn baseline: ~1.5 GB
- Headroom for concurrent requests and file I/O: ~4 GB
- 80 GB disk: OS (~10 GB), venv (~10 GB), model cache (~3 GB), agent_memory growth (~10-20 GB), logs (~5 GB)

**Alternative: CX42** (8 vCPU, 16 GB, €26/mo) if you expect high concurrency or run the embedding model on GPU-less CPU with heavy usage.

## 2. Initial Server Setup

Run these once as root on a fresh Ubuntu 24.04 VM:

```bash
# ── System updates ──
apt update && apt upgrade -y
apt install -y python3.12 python3.12-venv python3-pip git curl nginx certbot python3-certbot-nginx ufw

# ── Create agemem user (no sudo, no login shell) ──
useradd -m -s /bin/bash -r agemem
mkdir -p /opt/agemem /var/log/agemem /data/agemem
chown -R agemem:agemem /opt/agemem /var/log/agemem /data/agemem

# ── Firewall: only 22, 80, 443 ──
ufw default deny incoming
ufw default allow outgoing
ufw allow 22/tcp
ufw allow 80/tcp
ufw allow 443/tcp
ufw --force enable

# ── Install uv (as root, for the agemem user) ──
curl -LsSf https://astral.sh/uv/install.sh | sh
# Add to agemem's PATH:
echo 'export PATH="$HOME/.cargo/bin:$PATH"' >> /home/agemem/.bashrc
```

## 3. Application Deployment

### 3.1 Clone & Install

As the `agemem` user (`sudo -u agemem -i`):

```bash
cd /opt/agemem
git clone https://github.com/your-org/agemem.git .
uv sync
```

### 3.2 Configuration

Create `/opt/agemem/.env` (secrets — never committed):

```bash
# /opt/agemem/.env
API_KEY=sk-or-v1-your-openrouter-key
OPENROUTER_API_KEY=sk-or-v1-your-openrouter-key
ENABLE_SEMANTIC_SEARCH=true
HF_HOME=/data/agemem/models
UWOT_API_KEY=your-uwot-key
# Optional: Telegram bot
TELEGRAM_BOT_TOKEN=...
```

Create `/opt/agemem/config.yaml` for production:

```yaml
server:
  host: "127.0.0.1"     # Only listen on localhost — nginx handles TLS
  port: 8010
  cors_origins: ["https://your-domain.com"]
  reload: false

llm:
  base_url: "https://openrouter.ai/api/v1"
  model: "qwen/qwen3.6-35b-a3b"
  max_tokens: 12324
  temperature: 0.6
  api_key: null          # from .env API_KEY
  timeout: 300.0

learning_scorer:
  enabled: true
  base_url: "https://openrouter.ai/api/v1"
  model: "google/gemini-3-flash-preview"
  api_key: null
  max_tokens: 1024
  temperature: 0.6

tools:
  web_search: true
  browser: false
  corpus: true
  introspection: true
  email: false

memory:
  persist_dir: "/data/agemem/agent_memory"   # Persistent volume
  stm_token_limit: 6000
  enable_semantic_search: true
  semantic_embedding_model: "Qwen/Qwen3-Embedding-0.6B"
  semantic_embedding_dim: 1024
  enable_query_expansion: false
  query_expansion_n_variants: 3
  learning_score_prompt_every_n: 3
  trigger_every_n_turns: 5
  ltm_dedup_threshold: 0.7

search:
  uwot_enabled: true
  uwot_service_url: "http://localhost:8001"
  uwot_api_key: null

tenants:
  enabled: true
  dir: "tenants"
  max_per_registry: 50
```

Key differences from dev:
- `server.host: "127.0.0.1"` — nginx proxies, no direct exposure
- `server.reload: false` — no hot-reload in prod
- `memory.persist_dir: "/data/agemem/agent_memory"` — persistent data directory
- `logging` dir is handled by `API_BASE_DIR` env or defaults to `./logs` relative to CWD

### 3.3 Pre-warm the Embedding Model

The first request will be slow (model download + load). Pre-warm:

```bash
cd /opt/agemem
uv run python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('Qwen/Qwen3-Embedding-0.6B')"
```

This downloads the model to `HF_HOME` (~2 GB).

### 3.4 Directory Structure After Deploy

```
/opt/agemem/                  # Application code (git repo)
├── api/
├── agents/
├── core/
├── memory/
├── prompts/
├── tenants/
├── config.yaml
├── .env
└── ...

/data/agemem/                 # Persistent data (survives redeploys)
├── agent_memory/             # LTM + STM (SQLite + JSON)
│   ├── ltm_semantic.db
│   ├── ltm_store.json
│   └── stm_context.json
├── models/                   # HF_HOME — embedding model cache
└── logs/ -> /var/log/agemem  # Symlink to log partition

/var/log/agemem/              # Rotating logs (30-day retention)
├── interactions.log
├── llm_calls.log
├── tool_calls.log
├── memory_ops.log
└── debug.log
```

## 4. Process Management (systemd)

Create `/etc/systemd/system/agemem.service`:

```ini
[Unit]
Description=AgeMem API Server
After=network.target

[Service]
Type=simple
User=agemem
Group=agemem
WorkingDirectory=/opt/agemem
Environment=PATH=/usr/local/bin:/usr/bin:/bin
Environment=AGEMEM_CONFIG=/opt/agemem/config.yaml
Environment=HF_HOME=/data/agemem/models
Environment=HF_HUB_DISABLE_SYMLINKS_WARNING=1
# uv must be at /usr/local/bin because ProtectHome=yes hides /home
ExecStart=/usr/local/bin/uv run uvicorn api.app:app --host 127.0.0.1 --port 8010
Restart=always
RestartSec=5
StandardOutput=append:/var/log/agemem/server.log
StandardError=append:/var/log/agemem/server_error.log

# Security hardening
NoNewPrivileges=yes
PrivateTmp=yes
ProtectSystem=strict
ProtectHome=yes
ReadWritePaths=/opt/agemem /data/agemem /var/log/agemem
ReadOnlyPaths=/opt/agemem/tenants

[Install]
WantedBy=multi-user.target
```

Enable and start:

```bash
systemctl daemon-reload
systemctl enable agemem
systemctl start agemem
systemctl status agemem
```

## 5. Reverse Proxy (nginx + Let's Encrypt)

The canonical nginx config lives at [`infra/nginx.site`](nginx.site). `deploy.sh` deploys it automatically (replaces `YOUR_DOMAIN` via `sed`).

For manual setup:
```bash
sed "s/YOUR_DOMAIN/your-domain.com/g" infra/nginx.site > /etc/nginx/sites-available/agemem
ln -sf /etc/nginx/sites-available/agemem /etc/nginx/sites-enabled/
rm -f /etc/nginx/sites-enabled/default
nginx -t && systemctl reload nginx
certbot --nginx -d your-domain.com
```

## 6. Monitoring & Health Checks

### 6.1 Health Endpoint

`GET /health` returns `{"status": "ok", "version": "0.1.0"}`. Use it for:
- Hetzner load balancer health checks (if using cloud LB)
- Uptime monitoring (UptimeRobot, BetterStack, or self-hosted)
- systemd watchdog: add `WatchdogSec=30` and `Restart=on-failure` to the unit

### 6.2 Log Monitoring

```bash
# Live tail
journalctl -u agemem -f

# Error log
tail -f /var/log/agemem/server_error.log

# Tool calls (debug)
tail -f /var/log/agemem/tool_calls.log
```

### 6.3 Disk Monitoring

Set up a cron job to alert when disk usage exceeds 80%:

```bash
# /etc/cron.d/agemem-disk-check
0 * * * * agemem df -h /data | awk 'NR==2{if(substr($5,1,length($5)-1)>80) print "WARNING: /data usage >80%"}' | logger -t agemem-disk
```

## 7. Backup Strategy

### 7.1 What to Back Up

| Path | Content | Frequency |
|------|---------|-----------|
| `/data/agemem/agent_memory/` | LTM + STM (SQLite + JSON) | Daily |
| `/opt/agemem/tenants/` | Tenant configs | Weekly |
| `/opt/agemem/config.yaml` | Server config | Weekly |
| `/opt/agemem/.env` | Secrets | Weekly (encrypted) |

### 7.2 Backup Script

Run [`infra/backup.sh`](backup.sh) via cron (e.g., `0 3 * * *`). It uses zero-downtime SQLite `.backup` (safe because LTMStore serializes writes with `threading.RLock()`) and tar for JSON stores. Retains 30 days.

For off-server backups: add `rclone` or `scp` to copy to Hetzner Storage Box (€3/mo for 1 TB) or S3-compatible object storage.

## 8. Upgrade Procedure

```bash
#!/bin/bash
# /opt/agemem/infra/upgrade.sh

set -e

cd /opt/agemem

echo "=== Pulling latest code ==="
git pull origin main

echo "=== Installing dependencies ==="
uv sync

echo "=== Pre-warming model (verify) ==="
uv run python -c "from sentence_transformers import SentenceTransformer; print('model OK')"

echo "=== Restarting service ==="
systemctl restart agemem

echo "=== Health check ==="
sleep 3
curl -s http://127.0.0.1:8010/health | python3 -m json.tool

echo "=== Upgrade complete ==="
```

### Rollback

```bash
git checkout <previous-commit-hash>
uv sync
systemctl restart agemem
```

## 9. Scaling Considerations

| Concern | Solution |
|---------|----------|
| **Concurrent requests** | Increase CX size, or run multiple uvicorn workers (`--workers 4`) |
| **Embedding model RAM** | Share one `EmbeddingModule` singleton across orchestrators (tenant registry) |
| **SQLite write contention** | Already handled by `threading.RLock()` in LTMStore |
| **Multi-region** | Deploy separate instances, keep LTM per-region or use shared Storage Box |
| **High-volume tenants** | LRU registry caps at 50 concurrent orchestrators (configurable) |

## 10. Cost Estimate

| Item | Monthly Cost (€) |
|------|-----------------|
| Hetzner CX32 (4 vCPU, 8 GB, 80 GB) | ~13 |
| Storage Box 1 TB (off-site backup) | ~3 |
| Domain (optional) | ~1 |
| OpenRouter API (pay-per-token) | variable |
| **Total fixed** | **~17 €/mo** |

## 11. Security Checklist

- [ ] `.env` has `600` permissions, owned by `agemem` user
- [ ] API keys are never in `config.yaml` (use `.env` references)
- [ ] Firewall blocks all ports except 22, 80, 443
- [ ] SSH is key-only (`PasswordAuthentication no` in `/etc/ssh/sshd_config`)
- [ ] nginx `server_tokens off;` to hide version
- [ ] Automatic security updates: `apt install unattended-upgrades`
- [ ] Rate limiting on `/api/v1/` routes (nginx `limit_req`)
- [ ] CORS restricted to your frontend domain(s)
- [ ] systemd unit has `NoNewPrivileges=yes`, `ProtectSystem=strict`
