#!/usr/bin/env bash
# Pipeline test for run C without a model or quota: start the scripted stub LLM inside the job container, then run
# the real runner against it. The stub writes an ill-typed program, runs tcheck, then writes a well-typed one that
# does not match the tests, so "compiles" is expected to be false; the point is to exercise the mechanics.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
port=$((20000 + RANDOM % 20000))
python "$here/stub_llm.py" "$port" "$here/bad.ts" "$here/good.ts" 2>/tmp/stub.log &
sleep 1
export TCVA_OC_MODEL=stub/stub-model
export TCVA_OC_PROVIDER="{\"stub\":{\"npm\":\"@ai-sdk/openai-compatible\",\"name\":\"stub\",\"options\":{\"baseURL\":\"http://127.0.0.1:$port/v1\",\"apiKey\":\"x\"},\"models\":{\"stub-model\":{\"name\":\"stub\",\"tool_call\":true}}}}"
exec python "$here/../run_opencode.py" "$@"
