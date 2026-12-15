#!/usr/bin/env bash
# Pipeline test for run B: start the stub completions server inside the job container, then run the real runner.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
port=$((20000 + RANDOM % 20000))
python "$here/stub_completions.py" "$port" "$here/bad_body.txt" "$here/good_body.txt" 2>/tmp/stub.log &
sleep 1
export TCVA_B_BASE_URL="http://127.0.0.1:$port/v1" TCVA_B_MODEL=Qwen/Qwen2.5-32B-Instruct TCVA_B_TOKENIZER=Qwen/Qwen2.5-32B-Instruct
exec python "$here/../run_loop.py" "$@"
