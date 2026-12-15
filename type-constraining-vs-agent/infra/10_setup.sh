#!/usr/bin/env bash
# Idempotent setup: copy the code to every VM, build the image once on the build host, copy the identical image
# to the other VMs (skipped where the image ID already matches), then verify tsc on all of them.
# Usage: infra/10_setup.sh [--no-build] [--sync-only]
#   --no-build   reuse the image already on the build host
#   --sync-only  only copy the code
source "$(dirname "$0")/lib.sh"

BUILD=1; SYNC_ONLY=0
for a in "$@"; do
  case "$a" in
    --no-build) BUILD=0 ;;
    --sync-only) SYNC_ONLY=1 ;;
    *) die "unknown option $a" ;;
  esac
done

log "sync code"
on_hosts sync_code
[[ $SYNC_ONLY == 1 ]] && exit 0

B="$(build_host)"
if [[ $BUILD == 1 ]]; then
  log "build $TCVA_IMAGE on $B"
  rbash "$B" "$TCVA_DOCKERFILE" "$TCVA_REGISTRY" <<'EOF' 2>&1 | sed -u "s/^/[$B build] /"
cd "$RROOT/repo"
$DOCKER build --progress plain -f "$1" --build-arg "REGISTRY=$2" -t "$IMAGE" . > "../build.log" 2>&1 \
  || { tail -30 ../build.log; exit 1; }
tail -3 ../build.log
EOF
fi

image_id() { rbash "$1" <<'EOF'
$DOCKER image inspect -f '{{.Id}}' "$IMAGE" 2>/dev/null || true
EOF
}
WANT="$(image_id "$B")"
[[ -n "$WANT" ]] || die "no image $TCVA_IMAGE on build host $B"
log "image ${WANT:7:12}"

# Streams the image build host -> controller -> host. With 9 targets at ~0.7 GB each this goes through the controller;
# run the scripts from one of the VMs (e.g. the build host) if your workstation's uplink is slow.
distribute() {
  local h="$1"
  if [[ "$h" == "$B" ]]; then echo "build host"; return; fi
  if [[ "$(image_id "$h")" == "$WANT" ]]; then echo "image up to date"; return; fi
  echo "copying image"
  # shellcheck disable=SC2029
  rssh "$B" "$TCVA_DOCKER save $(printf %q "$TCVA_IMAGE") | gzip -1" | rssh "$h" "gunzip | $TCVA_DOCKER load -q"
  [[ "$(image_id "$h")" == "$WANT" ]] || { echo "image ID mismatch after load"; return 1; }
}
log "distribute image"
on_hosts distribute

verify() {
  rbash "$1" <<'EOF'
printf 'const x: number = 1;\n' > /tmp/tcva-ok.ts; printf 'const x: number = "a";\n' > /tmp/tcva-bad.ts
run() { $DOCKER run --rm --network none -v /tmp:/t:ro "$IMAGE" tsc --lib es2024 --target es2024 --strict "/t/$1" --outFile /dev/null >/dev/null; }
run tcva-ok.ts || { echo "tsc rejects a valid program"; exit 1; }
if run tcva-bad.ts; then echo "tsc accepts an invalid program"; exit 1; fi
rm -f /tmp/tcva-ok.ts /tmp/tcva-bad.ts
echo "ok: $($DOCKER run --rm --network none "$IMAGE" tsc --version)"
EOF
}
log "verify"
on_hosts verify
