# shellcheck shell=bash
# Shared helpers for the controller-side scripts (00_probe, 10_setup, 20_dispatch, 30_collect, 90_status, 99_stop).
# Sourced, not executed. Every setting can be overridden from the environment.

set -euo pipefail

INFRA_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(dirname "$INFRA_DIR")"            # type-constraining-vs-agent/

: "${TCVA_HOSTS_FILE:=$INFRA_DIR/hosts.txt}"
# Remote working directory, relative to the remote $HOME. "%h" is replaced by the host name
# (only useful when several "hosts" are the same machine, e.g. for testing).
: "${TCVA_REMOTE_ROOT:=tcva}"
: "${TCVA_IMAGE:=tcva:latest}"
: "${TCVA_DOCKER:=docker}"                     # e.g. "sudo docker" if your user is not in the docker group
: "${TCVA_SECRETS_FILE:=.config/tcva/secrets.env}"   # on each VM, relative to $HOME; never copied anywhere
: "${TCVA_SSH_OPTS:=-o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=30}"
: "${TCVA_STATE_DIR:=$REPO_DIR/state}"         # controller-side: job lists, collected results (gitignored)
: "${TCVA_BUILD_HOST:=}"                       # default: first host in hosts.txt
: "${TCVA_REGISTRY:=docker.io/library/}"       # base-image registry; mirror.gcr.io/library/ if Docker Hub returns 429
: "${TCVA_DOCKERFILE:=docker/Dockerfile}"      # relative to the repo dir

read -ra SSH_OPTS <<<"$TCVA_SSH_OPTS"
# shellcheck disable=SC2029  # callers quote remote commands themselves
rssh() { ssh "${SSH_OPTS[@]}" "$@"; }   # plain ssh with the configured options

log() { printf '%s %s\n' "$(date +%H:%M:%S)" "$*" >&2; }
die() { log "ERROR: $*"; exit 1; }

# Hosts from hosts.txt, or from TCVA_HOSTS="h1 h2" if set.
hosts() {
  if [[ -n "${TCVA_HOSTS:-}" ]]; then
    tr ' ' '\n' <<<"$TCVA_HOSTS" | sed '/^$/d'
  else
    sed -e 's/#.*//' -e 's/[[:space:]]//g' -e '/^$/d' "$TCVA_HOSTS_FILE"
  fi
}

build_host() { if [[ -n "$TCVA_BUILD_HOST" ]]; then echo "$TCVA_BUILD_HOST"; else hosts | head -n1; fi; }

# Remote root for host $1.
rroot() { echo "${TCVA_REMOTE_ROOT//%h/$1}"; }

# rbash HOST [ARGS...] < script : run a bash script on HOST from stdin; ARGS become $1.. there.
# The script starts in the remote $HOME with RROOT (absolute), IMAGE, DOCKER, SECRETS exported.
rbash() {
  local h="$1"; shift
  local pre
  pre="export RROOT=$(printf %q "$(rroot "$h")") IMAGE=$(printf %q "$TCVA_IMAGE") DOCKER=$(printf %q "$TCVA_DOCKER") SECRETS=$(printf %q "$TCVA_SECRETS_FILE"); set -euo pipefail; cd; [[ \$RROOT == /* ]] || RROOT=\$HOME/\$RROOT"
  # shellcheck disable=SC2029  # args are %q-quoted on purpose
  { echo "$pre"; cat; } | rssh "$h" "bash -s -- $(printf '%q ' "$@")"
}

# sync_code HOST : copy the repo dir (code only) to HOST:RROOT/repo.
sync_code() {
  local h="$1" root; root="$(rroot "$h")"
  # shellcheck disable=SC2029
  rssh "$h" "mkdir -p $(printf %q "$root/repo")"
  rsync -a --delete -e "ssh $TCVA_SSH_OPTS" \
    --exclude node_modules --exclude state/ --exclude runs/ --exclude __pycache__ \
    --exclude '*.env' --exclude '.env*' \
    "$REPO_DIR/" "$h:$root/repo/"
}

# on_hosts FN [ARGS...] : run "FN HOST ARGS..." on every host in parallel, prefix output with [host],
# report failed hosts, and return 1 if any failed.
on_hosts() {
  local fn="$1"; shift
  local -a hs pids; local h i failed=()
  mapfile -t hs < <(hosts)
  [[ ${#hs[@]} -gt 0 ]] || die "no hosts"
  for h in "${hs[@]}"; do
    ( "$fn" "$h" "$@" 2>&1 | sed -u "s/^/[$h] /" ; exit "${PIPESTATUS[0]}" ) &
    pids+=("$!")
  done
  for i in "${!hs[@]}"; do
    wait "${pids[$i]}" || failed+=("${hs[$i]}")
  done
  if [[ ${#failed[@]} -gt 0 ]]; then
    log "failed on: ${failed[*]}"; return 1
  fi
}

# Load and validate an experiment file (infra/experiments/NAME.env). Sets EXP_FILE and the EXP_* variables.
load_exp() {
  EXP_FILE="$1"
  [[ -f "$EXP_FILE" ]] || die "no experiment file: $EXP_FILE"
  # shellcheck disable=SC1090
  source "$EXP_FILE"
  local v
  for v in EXP RUNNER FAMILIES SEEDS PARALLEL MAX_TRIES JOB_TIMEOUT NETWORK NEEDS_SECRETS; do
    [[ -n "${!v:-}" ]] || die "$EXP_FILE: $v is not set"
  done
  [[ "$EXP" =~ ^[A-Za-z0-9_.-]+$ ]] || die "EXP must match [A-Za-z0-9_.-]+"
  if grep -q CHANGE_ME "$EXP_FILE" && [[ "${ENV_VARS:-} ${RUNNER}" == *CHANGE_ME* ]]; then
    die "$EXP_FILE still contains CHANGE_ME (e.g. VLLM_URL): fill it in first"
  fi
}

# Name of an experiment given either a name or a path to its .env file.
exp_name() {
  if [[ -f "$1" ]]; then (load_exp "$1"; echo "$EXP"); else echo "$1"; fi
}
