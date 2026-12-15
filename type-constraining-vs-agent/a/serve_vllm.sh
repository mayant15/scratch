#!/usr/bin/env bash
# Option 2 for run B: serve Qwen2.5-32B-Instruct (bf16, the paper's weights) behind an OpenAI-compatible completions
# endpoint on a GPU machine, for loop/run_loop.py (TCVA_B_BASE_URL=http://THIS_HOST:8000/v1). Not on OpenRouter.
# Usage: a/serve_vllm.sh [MODEL]   (stop with: docker rm -f tcva-vllm)
# The VMs must reach this host on port 8000; restrict it to them (firewall), vLLM has no authentication here.
set -euo pipefail
MODEL="${1:-Qwen/Qwen2.5-32B-Instruct}"
: "${HF_CACHE:=$HOME/.cache/tcva-hf}" "${VLLM_IMAGE:=vllm/vllm-openai:v0.35.0}" "${GPUS:=all}"
mkdir -p "$HF_CACHE"
exec docker run -d --name tcva-vllm --gpus "$GPUS" --ipc host -p 8000:8000 -v "$HF_CACHE:/root/.cache/huggingface" \
  "$VLLM_IMAGE" --model "$MODEL" --dtype bfloat16 --max-model-len 8192 --seed 0
