#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
use_q8=false
namespaces=multi_agent_v1,collaboration,mcp__exa
if [[ ${QWEN_SOLO:-0} == 1 ]]; then
    namespaces=mcp__exa
    use_q8=true
fi
export LLAMA_RESPONSES_NAMESPACES="${LLAMA_RESPONSES_NAMESPACES-$namespaces}"
if [[ ${TELEMETRY:-0} == 1 ]]; then
    umask 077
    export LLAMA_TELEMETRY_FILE="${LLAMA_TELEMETRY_FILE:-$PWD/.telemetry/requests.jsonl}"
    mkdir -p "$(dirname "$LLAMA_TELEMETRY_FILE")"
fi
# Preserve CLI overrides without passing duplicate context or parallel flags.
ctx=${CTX:-65536}
parallel=${PARALLEL:-1}
args=()
custom_kv=false
while (( $# )); do
    case "$1" in
        -c|--ctx-size) ctx=${2:?missing context size}; shift ;;
        -np|--parallel) parallel=${2:?missing slot count}; shift ;;
        --ctx-size=*) ctx=${1#*=} ;;
        --parallel=*) parallel=${1#*=} ;;
        -ctk|-ctv|--cache-type-k|--cache-type-v|--cache-type-k=*|--cache-type-v=*)
            custom_kv=true
            args+=("$1") ;;
        *) args+=("$1") ;;
    esac
    shift
done
# Leave room for GPU expert caching at large contexts on the reference 8 GiB GPU.
if [[ $ctx =~ ^[0-9]+$ ]] && (( 10#$ctx > 65536 )); then
    use_q8=true
fi
if [[ $use_q8 == true && $custom_kv == false ]]; then
    echo "Using Q8_0 KV cache for $ctx total tokens to preserve MoE cache space." >&2
    args+=(-ctk q8_0 -ctv q8_0)
fi
export LLAMA_REQUIRE_MOE_CACHE="${LLAMA_REQUIRE_MOE_CACHE:-1}"
exec "${LLAMA_SERVER:-./llama.cpp/build/bin/llama-server}" \
    -m "${MODEL_DIR:-models}/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf" \
    -a qwen4 --moe-cache-fit --lazy-mode on --no-warmup --no-mmproj \
    -c "$ctx" -np "$parallel" --reasoning off --host 127.0.0.1 \
    --port "${PORT:-18183}" --sse-ping-interval 10 "${args[@]}"
