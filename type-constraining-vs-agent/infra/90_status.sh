#!/usr/bin/env bash
# Progress of an experiment on every VM: worker alive?, shard size, done, failed, running containers.
# Usage: infra/90_status.sh NAME|infra/experiments/NAME.env
source "$(dirname "$0")/lib.sh"

[[ $# == 1 ]] || die "usage: $0 EXP"
EXP="$(exp_name "$1")"

status() { rbash "$1" "$EXP" <<'EOS'
d="$RROOT/runs/$1"
[[ -d "$d" ]] || { echo "not dispatched here"; exit 0; }
state=idle
[[ -f "$d/out/STOP" ]] && echo "STOPPED (circuit breaker): $(cat "$d/out/STOP")"
if [[ -f "$d/worker.pid" ]] && kill -0 "$(cat "$d/worker.pid")" 2>/dev/null; then state=running; fi
shard=$(wc -l <"$d/shard.tsv" 2>/dev/null || echo 0)
done_shard=0
while read -r j; do if [[ -f "$d/done/$j" ]]; then done_shard=$((done_shard + 1)); fi; done < <(cut -f1 "$d/shard.tsv" 2>/dev/null)
printf '%-8s shard %5d  done %5d  failed %4d  containers %2d  retries %4d\n' "$state" "$shard" "$done_shard" \
  "$(find "$d/failed" -type f 2>/dev/null | wc -l)" \
  "$($DOCKER ps -q --filter "label=tcva.exp=$1" | wc -l)" \
  "$(grep -c ' attempt ' "$d/worker.log" 2>/dev/null || true)"
EOS
}
on_hosts status
