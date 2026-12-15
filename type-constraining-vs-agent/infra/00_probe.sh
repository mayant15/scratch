#!/usr/bin/env bash
# Probe every VM: resources, Docker, image, secrets file, network to the APIs. Changes nothing.
# Usage: infra/00_probe.sh                      (add TCVA_VLLM_URL=http://GPU_HOST:8000/v1 to check the vLLM server)
source "$(dirname "$0")/lib.sh"

probe() {
  rbash "$1" "${TCVA_VLLM_URL:-}" <<'EOF'
echo "cpus=$(nproc) mem_gb=$(awk '/MemTotal/{printf "%.0f", $2/1048576}' /proc/meminfo) disk_free_gb=$(df -Pk . | awk 'NR==2{printf "%.0f", $4/1048576}')"
missing=""
for t in rsync flock timeout setsid xargs curl; do command -v "$t" >/dev/null || missing="$missing $t"; done
[[ -z "$missing" ]] || { echo "MISSING host tools:$missing (apt-get install rsync util-linux coreutils findutils curl)"; exit 1; }
if ! $DOCKER info >/dev/null 2>&1; then echo "docker: NOT USABLE (installed? in docker group? set TCVA_DOCKER='sudo docker')"; exit 1; fi
echo "docker=$($DOCKER version -f '{{.Server.Version}}')"
if id=$($DOCKER image inspect -f '{{.Id}}' "$IMAGE" 2>/dev/null); then
  echo "image=$IMAGE ${id:7:12} tsc=$($DOCKER run --rm --network none "$IMAGE" tsc --version | awk '{print $2}')"
  net() { $DOCKER run --rm "$IMAGE" curl -sS -o /dev/null -m 15 -w '%{http_code}' "$1" 2>/dev/null || echo FAIL; }
else
  echo "image=$IMAGE MISSING (run infra/10_setup.sh)"
  net() { curl -sS -o /dev/null -m 15 -w '%{http_code}' "$1" 2>/dev/null || echo FAIL; }
fi
# Any HTTP status means the host is reachable; FAIL means no connection.
echo "net: opencode.ai (Go/Zen)=$(net https://opencode.ai/zen/v1/models)"
# vLLM: 200 = up and open, 401 = up and needs VLLM_API_KEY, FAIL = unreachable or not started.
[[ -n "$1" ]] && echo "vllm: $1/models=$(net "$1/models")"
if [[ -f "$SECRETS" ]]; then
  mode=$(stat -c %a "$SECRETS")
  echo "secrets=$SECRETS mode=$mode keys=$(sed -n 's/^\([A-Za-z_][A-Za-z0-9_]*\)=.*/\1/p' "$SECRETS" | paste -sd, -)"
  [[ "$mode" == 600 || "$mode" == 400 ]] || echo "WARNING: chmod 600 $SECRETS"
else
  echo "secrets=$SECRETS MISSING (needed for B/C, not for the smoke test)"
fi
EOF
}

on_hosts probe
