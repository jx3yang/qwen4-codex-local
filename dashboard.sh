#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export LLAMA_TELEMETRY_FILE="${LLAMA_TELEMETRY_FILE:-$PWD/.telemetry/requests.jsonl}"
exec python3 llama.cpp/tools/server/telemetry/dashboard.py "$@"
