#!/usr/bin/env bash
# Copy results, failure markers and logs of an experiment from every VM to state/EXP/hosts/HOST/,
# then merge them into state/EXP/results.jsonl (one line per finished job). Safe to run while workers run.
# Usage: infra/30_collect.sh NAME|infra/experiments/NAME.env
source "$(dirname "$0")/lib.sh"

[[ $# == 1 ]] || die "usage: $0 EXP"
EXP="$(exp_name "$1")"
S="$TCVA_STATE_DIR/$EXP"; mkdir -p "$S/hosts"

fetch() {
  local h="$1" src; src="$(rroot "$h")/runs/$EXP"
  mkdir -p "$S/hosts/$h"
  rsync -a -e "ssh $TCVA_SSH_OPTS" --exclude '*.tmp' --exclude worker.lock \
    "$h:$src/" "$S/hosts/$h/" 2>/dev/null || { echo "nothing to fetch"; return 0; }
  echo "out=$(find "$S/hosts/$h/out" -name '*.json' 2>/dev/null | wc -l) failed=$(find "$S/hosts/$h/failed" -type f 2>/dev/null | wc -l)"
}
on_hosts fetch || log "some hosts could not be fetched; merging what is there"

# A job finished on two VMs (possible only after a manual re-dispatch) is kept once.
declare -A seen=()
: >"$S/results.jsonl.tmp"
for f in "$S"/hosts/*/out/*.json; do
  [[ -e "$f" ]] || continue
  b="$(basename "$f")"
  [[ -n "${seen[$b]:-}" ]] && continue
  seen[$b]=1
  cat "$f" >>"$S/results.jsonl.tmp"
done
mv "$S/results.jsonl.tmp" "$S/results.jsonl"

jobs=$( [[ -f "$S/jobs.tsv" ]] && wc -l <"$S/jobs.tsv" || echo '?')
nfailed=$(find "$S"/hosts/*/failed -type f 2>/dev/null | wc -l)
log "$EXP: ${#seen[@]} results / $jobs jobs, $nfailed failed -> $S/results.jsonl"
