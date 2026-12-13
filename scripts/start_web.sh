#!/usr/bin/env bash
# Start the web server (upload page + 3D viewer) on the GPU server.
#
#   bash scripts/start_web.sh
#   PORT=8090 bash scripts/start_web.sh          # any config key can be overridden this way
#
# Checks first: free port, free GPU, free disk on runs_dir. Then prints the SSH
# command to run on your own computer and starts uvicorn in the foreground
# (Ctrl+C stops it; run it inside tmux to keep it alive after you log out).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

# python of the app env: APP_PYTHON, else `conda run` in the innoconnect-app env
if [ -n "${APP_PYTHON:-}" ]; then
  PY=("$APP_PYTHON")
else
  command -v conda >/dev/null || { echo "conda not found; set APP_PYTHON=/path/to/python"; exit 1; }
  PY=(conda run --no-capture-output -n "${APP_ENV:-innoconnect-app}" python)
fi

read -r HOST PORT RUNS < <("${PY[@]}" -c "
from pipeline.config import load_config; c = load_config()
print(c.get('host', '127.0.0.1'), c.get('port', 8000), c['runs_dir'])")

# ---- port -------------------------------------------------------------------
in_use() {
  if command -v ss >/dev/null; then ss -ltn "sport = :$1" | grep -q LISTEN
  else lsof -nP -iTCP:"$1" -sTCP:LISTEN >/dev/null 2>&1; fi
}
if in_use "$PORT"; then
  echo "port $PORT is already in use (another service, or this demo is already running)."
  echo "pick another one:  PORT=8090 bash scripts/start_web.sh"
  exit 1
fi

# ---- GPU (informational: jobs refuse to start on a busy GPU anyway) ----------
"${PY[@]}" -c "
from pipeline.config import load_config; from pipeline.gpu import check_gpu
ok, msg = check_gpu(load_config()); print(msg if ok else '[warning] ' + msg)" || true

# ---- disk -------------------------------------------------------------------
mkdir -p "$RUNS"
AVAIL_GB=$(df -Pk "$RUNS" | awk 'NR==2 {printf "%d", $4/1024/1024}')
echo "runs_dir: $RUNS  (${AVAIL_GB} GB free)"
[ "$AVAIL_GB" -lt 20 ] && echo "[warning] less than 20 GB free for job outputs; set runs_dir to a bigger disk in config.local.yaml"

# ---- how to open it -----------------------------------------------------------
IP=$( (hostname -I 2>/dev/null || true) | awk '{print $1}')
echo
echo "=================================================================="
if [ "$HOST" = "127.0.0.1" ] || [ "$HOST" = "localhost" ]; then
  echo " On YOUR computer, open a tunnel (keep that terminal open):"
  echo "     ssh -L 8000:localhost:${PORT} ${USER}@${IP:-<server-ip>}"
  echo " then browse to  http://localhost:8000"
else
  echo " Listening on ${HOST}:${PORT} -- reachable from the network (no login!)"
  echo " browse to  http://${IP:-<server-ip>}:${PORT}"
fi
echo "=================================================================="
echo

exec "${PY[@]}" -m app.main
