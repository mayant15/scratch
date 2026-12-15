#!/usr/bin/env bash
# Serve one model with vLLM behind an OpenAI-compatible API on a GPU machine. Shared by the arms that call a model
# over HTTP: B (completions endpoint, run_loop.py) and C with TCVA_OC_BACKEND=vllm (chat + tool calls, OpenCode).
# A cannot use it: constrained decoding masks the next-token distribution inside the artifact's own decoding loop.
#
# Usage: serve/serve_vllm.sh [MODEL]          (default Qwen/Qwen2.5-32B-Instruct, bf16, the paper's weights)
# Stop:  docker rm -f tcva-vllm               Logs: docker logs -f tcva-vllm
# Then point the experiments at it: VLLM_URL=http://THIS_HOST:PORT/v1 in infra/experiments/{b,b_pilot,c,c_pilot}.env.
#
# Auth: if the secrets file has VLLM_API_KEY, vLLM requires it (Authorization: Bearer); put the same line in the
# VMs' secrets files. Without it the endpoint is open: then restrict PORT to the VMs with a firewall.
# GPU memory: Qwen2.5-32B in bf16 needs ~65 GB for weights plus KV cache, so one 80 GB GPU (TP=1) or two 48 GB (TP=2).
# Do not run A on the same GPUs at the same time: each needs the full model in memory.
set -euo pipefail
MODEL="${1:-Qwen/Qwen2.5-32B-Instruct}"
: "${PORT:=8000}" "${TP:=1}" "${GPUS:=all}" "${MAX_MODEL_LEN:=32768}" "${GPU_MEM:=0.92}"
: "${HF_CACHE:=$HOME/.cache/tcva-hf}" "${SECRETS_FILE:=$HOME/.config/tcva/secrets.env}"
: "${VLLM_IMAGE:=vllm/vllm-openai:v0.35.0}"
# Tool calling for OpenCode (C). hermes is vLLM's parser for Qwen2.5; set TOOL_PARSER="" to disable.
: "${TOOL_PARSER:=hermes}"
mkdir -p "$HF_CACHE"
env_file=()
[[ -f "$SECRETS_FILE" ]] && env_file=(--env-file "$SECRETS_FILE")   # VLLM_API_KEY, HF_TOKEN
tools=()
[[ -n "$TOOL_PARSER" ]] && tools=(--enable-auto-tool-choice --tool-call-parser "$TOOL_PARSER")
docker run -d --name tcva-vllm --gpus "$GPUS" --ipc host -p "$PORT:8000" "${env_file[@]}" \
  -v "$HF_CACHE:/root/.cache/huggingface" "$VLLM_IMAGE" \
  --model "$MODEL" --dtype bfloat16 --max-model-len "$MAX_MODEL_LEN" --tensor-parallel-size "$TP" \
  --gpu-memory-utilization "$GPU_MEM" --seed 0 --generation-config vllm "${tools[@]}"
echo "starting; wait until 'curl -s localhost:$PORT/v1/models' lists $MODEL (docker logs -f tcva-vllm)"
