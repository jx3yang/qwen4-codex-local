#!/usr/bin/env bash
# Explicit, foreground recording for a future session. Never attach to an existing server.
set -euo pipefail
cd "$(dirname "$0")"
umask 077
if [[ -n ${LLAMA_MOE_CACHE_TRACE:-} ]]; then
    echo 'Unset LLAMA_MOE_CACHE_TRACE before using buffered capture.' >&2
    exit 1
fi
mkdir -p .telemetry
dir=$(mktemp -d "$PWD/.telemetry/routes.XXXXXXXX")
export LLAMA_MOE_ROUTE_FILE="$dir/routes.mct"
printf 'After graceful shutdown, replay with\npython3 %q %q\n' \
    "$PWD/llama.cpp/scripts/moe-cache-replay.py" "$LLAMA_MOE_ROUTE_FILE" >&2
exec ./server.sh "$@"
