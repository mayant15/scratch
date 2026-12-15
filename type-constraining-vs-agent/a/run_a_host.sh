#!/usr/bin/env bash
# Run A for one model on a GPU machine (not the svivum VMs: they have no GPU).
# Usage: a/run_a_host.sh MODEL [OUT_DIR]      e.g. a/run_a_host.sh Qwen/Qwen2.5-32B-Instruct
# Needs: Docker + NVIDIA container toolkit, the image (docker build -f a/Dockerfile -t tcva-a:cu124 .), enough GPU
# memory for the model in bf16 (32-34B: ~80 GB, e.g. 1x H100/A100-80GB; the artifact spreads it with device_map=auto),
# and ~70 GB of disk for weights under $HF_CACHE. Gated models (Gemma 2) need HF_TOKEN in $SECRETS_FILE.
# Other settings pass through: FAMILIES, SEEDS, CONSTRAINED, TASK_IDS (see a/run_a.sh). Resumable: run it again.
set -euo pipefail
MODEL="${1:?usage: $0 MODEL [OUT_DIR]}"
OUT="${2:-$PWD/runs_a/${MODEL//\//_}}"
: "${IMAGE:=tcva-a:cu124}" "${HF_CACHE:=$HOME/.cache/tcva-hf}" "${SECRETS_FILE:=$HOME/.config/tcva/secrets.env}"
: "${GPUS:=all}" "${DEVICE:=cuda}"
mkdir -p "$OUT" "$HF_CACHE"
env_file=()
[[ -f "$SECRETS_FILE" ]] && env_file=(--env-file "$SECRETS_FILE")
gpu=()
[[ "$DEVICE" == cuda ]] && gpu=(--gpus "$GPUS")
exec docker run --rm "${gpu[@]}" "${env_file[@]}" --shm-size 16g \
  -e MODEL="$MODEL" -e DEVICE="$DEVICE" -e OUT=/work/out \
  -e FAMILIES="${FAMILIES:-synth,translate,repair}" -e SEEDS="${SEEDS:-0,1,2,3}" \
  -e CONSTRAINED="${CONSTRAINED:-True,False}" -e TASK_IDS="${TASK_IDS:-}" \
  -v "$HF_CACHE:/hf" -v "$OUT:/work/out" "$IMAGE" run_a.sh
