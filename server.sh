#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export LLAMA_RESPONSES_NAMESPACES="${LLAMA_RESPONSES_NAMESPACES-multi_agent_v1,collaboration,mcp__exa}"
if [[ ${TELEMETRY:-0} == 1 ]]; then
    umask 077
    export LLAMA_TELEMETRY_FILE="${LLAMA_TELEMETRY_FILE:-$PWD/.telemetry/requests.jsonl}"
    mkdir -p "$(dirname "$LLAMA_TELEMETRY_FILE")"
fi
exec "${LLAMA_SERVER:-./llama.cpp/build/bin/llama-server}" \
    -m "${MODEL_DIR:-models}/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf" \
    -a qwen4 --moe-cache-fit --lazy-mode on --no-warmup --no-mmproj \
    -c "${CTX:-65536}" -np 1 --reasoning off --host 127.0.0.1 \
    --port "${PORT:-18183}" --sse-ping-interval 10 "$@"
