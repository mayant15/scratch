#!/usr/bin/env bash
# Dispatch an experiment: sync code, build the job list, skip jobs already done on any VM, shard the rest by
# problem (all seeds of a problem go to the same VM) and start one background worker per VM.
# Re-running it resumes: finished jobs are skipped, failed ones are retried. To move work off a dead VM,
# remove it from hosts.txt (or set TCVA_HOSTS) and re-run; its finished results stay on it until collected.
# Usage: infra/20_dispatch.sh infra/experiments/NAME.env
source "$(dirname "$0")/lib.sh"

[[ $# == 1 ]] || die "usage: $0 infra/experiments/NAME.env"
load_exp "$1"
S="$TCVA_STATE_DIR/$EXP"; mkdir -p "$S"

log "sync code"
on_hosts sync_code

busy() { rbash "$1" "$EXP" <<'EOF'
p="$RROOT/runs/$1/worker.pid"
if [[ -f "$p" ]] && kill -0 "$(cat "$p")" 2>/dev/null; then echo "worker running (pid $(cat "$p"))"; exit 1; fi
EOF
}
log "check for running workers"
on_hosts busy || die "a worker for $EXP is still running: wait (90_status.sh) or stop it (99_stop.sh)"

B="$(build_host)"
log "job list (generated in the image on $B)"
rbash "$B" "$FAMILIES" "$SEEDS" "${LIMIT:-0}" >"$S/jobs.tsv" <<'EOF'
$DOCKER run --rm --network none -v "$RROOT/repo:/work/repo:ro" "$IMAGE" \
  python /work/repo/infra/make_jobs.py --families "$1" --seeds "$2" --limit "$3"
EOF
total=$(wc -l <"$S/jobs.tsv")
[[ $total -gt 0 ]] || die "empty job list"

log "collect done markers"
: >"$S/done.txt"
list_done() { rbash "$1" "$EXP" <<'EOF'
ls "$RROOT/runs/$1/done" 2>/dev/null || true
EOF
}
mapfile -t HS < <(hosts)
for h in "${HS[@]}"; do list_done "$h"; done | sort -u >"$S/done.txt"
awk -F'\t' 'FILENAME == ARGV[1] {d[$1]=1; next} !($1 in d)' "$S/done.txt" "$S/jobs.tsv" >"$S/pending.tsv"
pending=$(wc -l <"$S/pending.tsv")
log "$total jobs, $(wc -l <"$S/done.txt") done, $pending pending"
[[ $pending -gt 0 ]] || { log "nothing to do"; exit 0; }

# Round-robin over problems (family + key), in job-list order.
n=${#HS[@]}
rm -f "$S"/shard.*.tsv
awk -F'\t' -v n="$n" -v dir="$S" '
  { g = $2 "\t" $3; if (!(g in idx)) idx[g] = k++ % n; print > (dir "/shard." idx[g] ".tsv") }' "$S/pending.tsv"

{
  echo "dispatched $(date -u +%FT%TZ) exp=$EXP pending=$pending hosts=$n"
  echo "repo commit $(git -C "$REPO_DIR" rev-parse HEAD 2>/dev/null || echo unknown)$(git -C "$REPO_DIR" diff --quiet HEAD -- . 2>/dev/null || echo ' (dirty)')"
  # shellcheck disable=SC2016  # expands remotely
  echo "image on $B: $(rbash "$B" <<<'$DOCKER image inspect -f "{{.Id}}" "$IMAGE"')"
} >>"$S/dispatch.log"

start() {
  local h="$1" i shard
  for i in "${!HS[@]}"; do [[ "${HS[$i]}" == "$h" ]] && break; done
  shard="$S/shard.$i.tsv"
  [[ -s "$shard" ]] || { echo "no jobs"; return 0; }
  # shellcheck disable=SC2029
  rssh "$h" "mkdir -p $(printf %q "$(rroot "$h")/runs/$EXP")"
  rsync -a -e "ssh $TCVA_SSH_OPTS" "$EXP_FILE" "$h:$(rroot "$h")/runs/$EXP/exp.env"
  rsync -a -e "ssh $TCVA_SSH_OPTS" "$shard" "$h:$(rroot "$h")/runs/$EXP/shard.tsv"
  rbash "$h" "$EXP" <<'EOF'
cd "$RROOT"
if [[ -f "runs/$1/out/STOP" ]]; then echo "clearing STOP: $(cat "runs/$1/out/STOP")"; rm -f "runs/$1/out/STOP"; fi
nohup setsid bash repo/infra/worker.sh run "$1" >>"runs/$1/worker.out" 2>&1 </dev/null &
sleep 1
echo "started: $(wc -l <"runs/$1/shard.tsv") jobs, pid $(cat "runs/$1/worker.pid" 2>/dev/null || echo '?')"
EOF
}
log "start workers"
on_hosts start
log "dispatched; watch with: infra/90_status.sh $EXP"
