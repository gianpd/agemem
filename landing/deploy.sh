#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
CADDY_CONTAINER="hetzner-caddy-gateway"

echo "=== agemem.io landing deploy ==="

# 1. Copy landing page + static assets into the container's /srv
docker cp "$SCRIPT_DIR/index.html" "$CADDY_CONTAINER:/srv/agemem-landing/index.html"
docker cp "$SCRIPT_DIR/logo.png"    "$CADDY_CONTAINER:/srv/agemem-landing/logo.png"

# 2. Copy caddy site file into the container's import dir
docker cp "$SCRIPT_DIR/agemem.io.caddy" "$CADDY_CONTAINER:/etc/caddy/sites/agemem.io.caddy"

# 3. Validate and restart Caddy
# (admin off in main Caddyfile means caddy reload won't work, must restart)
docker exec "$CADDY_CONTAINER" caddy validate --config /etc/caddy/Caddyfile
docker restart "$CADDY_CONTAINER"

# 4. Verify
sleep 2
HTTP=$(curl -s -o /dev/null -w "%{http_code}" "https://agemem.io")
echo ""
if [ "$HTTP" = "200" ]; then
    echo "=== Done — https://agemem.io ($HTTP) ==="
else
    echo "=== WARNING: got HTTP $HTTP, expected 200 ==="
    exit 1
fi
