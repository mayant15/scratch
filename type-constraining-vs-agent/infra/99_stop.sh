#!/usr/bin/env bash
# Stop an experiment's workers and containers on every VM. Finished results and markers are kept;
# re-running 20_dispatch.sh resumes.
# Usage: infra/99_stop.sh NAME|infra/experiments/NAME.env
source "$(dirname "$0")/lib.sh"

[[ $# == 1 ]] || die "usage: $0 EXP"
EXP="$(exp_name "$1")"

stop() { rbash "$1" "$EXP" <<'EOS'
d="$RROOT/runs/$1"
if [[ -f "$d/worker.pid" ]]; then
  pid=$(cat "$d/worker.pid")
  kill -TERM -- "-$pid" 2>/dev/null && echo "stopped worker $pid" || echo "worker $pid not running"
  rm -f "$d/worker.pid"
fi
ids=$($DOCKER ps -q --filter "label=tcva.exp=$1")
if [[ -n "$ids" ]]; then $DOCKER rm -f $ids >/dev/null 2>&1 || true; echo "removed $(wc -w <<<"$ids") containers"; fi
EOS
}
on_hosts stop
