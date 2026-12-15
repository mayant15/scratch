#!/usr/bin/env bash
# Runs ON a VM, started by 20_dispatch.sh. Not meant to be called by hand.
#   worker.sh run EXP        process runs/EXP/shard.tsv with PARALLEL slots (one at a time per VM, via flock)
#   worker.sh one EXP LINE   process one job line: job_id<TAB>family<TAB>key<TAB>seed
# Expects cwd = remote root and IMAGE, DOCKER, SECRETS in the environment (set by lib.sh's rbash).
# Per job: a fresh container (fresh workspace for agents), up to MAX_TRIES attempts with exponential backoff.
# Markers: runs/EXP/done/JOB (complete), runs/EXP/failed/JOB (last exit code after MAX_TRIES).
set -euo pipefail

mode="$1"; EXP="$2"
ROOT="$(pwd)"
D="$ROOT/runs/$EXP"
# shellcheck disable=SC1091
source "$D/exp.env"
: "${IMAGE:?}" "${DOCKER:?}" "${SECRETS:?}"
: "${BACKOFF:=5}" "${DOCKER_ARGS:=}" "${LIMIT:=0}"

run_one() {
  local jid fam key seed attempt rc=0 name log
  IFS=$'\t' read -r jid fam key seed <<<"$1"
  [[ -f "$D/done/$jid" ]] && return 0
  [[ -f "$D/out/STOP" ]] && return 0   # circuit breaker (e.g. API quota exhausted): leave the job pending
  rm -f "$D/failed/$jid"
  name="tcva-$EXP-$jid"
  local -a secrets=() envs=() kv
  for kv in ${ENV_VARS:-}; do envs+=(-e "$kv"); done
  if [[ "$NEEDS_SECRETS" == 1 ]]; then
    [[ -f "$HOME/$SECRETS" ]] || { echo "missing $HOME/$SECRETS" > "$D/failed/$jid"; return 0; }
    secrets=(--env-file "$HOME/$SECRETS")
  fi
  for ((attempt = 1; attempt <= MAX_TRIES; attempt++)); do
    rm -f "$D/out/$jid.json"
    log="$D/logs/$jid.$attempt.log"
    rc=0
    # Outer timeout is a safety net; the inner one (inside the container) is the real limit.
    # shellcheck disable=SC2086
    timeout $((JOB_TIMEOUT + 60)) $DOCKER run --rm --name "$name" --label "tcva.exp=$EXP" \
      --network "$NETWORK" --user "$(id -u):$(id -g)" -e HOME=/tmp \
      -e "TCVA_EXP=$EXP" -e "TCVA_ATTEMPT=$attempt" -e "TCVA_HOST=$(hostname)" \
      "${envs[@]}" "${secrets[@]}" $DOCKER_ARGS \
      -v "$ROOT/repo:/work/repo:ro" -v "$D/out:/work/out" \
      "$IMAGE" timeout "$JOB_TIMEOUT" $RUNNER \
      --job-id "$jid" --family "$fam" --key "$key" --seed "$seed" --out "/work/out/$jid.json" \
      >"$log" 2>&1 || rc=$?
    if [[ -f "$D/out/STOP" ]]; then return 0; fi
    if [[ $rc == 0 && -s "$D/out/$jid.json" ]]; then
      touch "$D/done/$jid"
      return 0
    fi
    [[ $rc == 0 ]] && rc=99   # exited 0 without writing a result
    $DOCKER rm -f "$name" >/dev/null 2>&1 || true
    echo "$(date +%T) $jid attempt $attempt exit $rc" >>"$D/worker.log"
    ((attempt < MAX_TRIES)) && sleep $((BACKOFF * 2 ** (attempt - 1)))
  done
  echo "$rc" >"$D/failed/$jid"
}

case "$mode" in
  run)
    mkdir -p "$D/out" "$D/done" "$D/failed" "$D/logs"
    exec 9>"$D/worker.lock"
    flock -n 9 || { echo "worker for $EXP already running"; exit 1; }
    echo $$ >"$D/worker.pid"
    echo "$(date +%T) start: $(wc -l <"$D/shard.tsv") jobs, $PARALLEL slots" >>"$D/worker.log"
    xargs -d '\n' -P "$PARALLEL" -n 1 bash "$0" one "$EXP" <"$D/shard.tsv" || true
    echo "$(date +%T) finished" >>"$D/worker.log"
    rm -f "$D/worker.pid"
    ;;
  one)
    run_one "$3"
    ;;
  *)
    echo "usage: worker.sh run|one EXP [LINE]" >&2; exit 2 ;;
esac
