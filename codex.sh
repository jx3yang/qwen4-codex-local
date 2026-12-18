#!/usr/bin/env bash
set -euo pipefail
url="http://127.0.0.1:${PORT:-18183}"
if ! props=$(curl -fsS --max-time 10 "$url/props"); then
    echo "Qwen4 unreachable at $url. Start server.sh and wait for model loaded." >&2
    exit 1
fi
ctx=$(python3 -c 'import json,sys; print(int(json.load(sys.stdin)["default_generation_settings"]["n_ctx"]))' <<<"$props")
search_args=()
if [[ ${QWEN_WEB_SEARCH:-1} == 1 ]]; then
    search_args=(-c 'mcp_servers.exa={required=true,url="https://mcp.exa.ai/mcp?tools=web_search_exa",enabled_tools=["web_search_exa"]}')
fi
exec codex -m qwen4 -c 'model_provider="llamacpp"' \
    -c "features.apps=false" \
    -c 'web_search="disabled"' \
    "${search_args[@]}" \
    -c "model_context_window=$ctx" -c "model_auto_compact_token_limit=$((ctx*3/5))" \
    -c "tool_output_token_limit=2048" \
    -c 'agents.max_threads=6' -c 'agents.max_depth=1' \
    -c "model_providers.llamacpp={name=\"llama.cpp\",base_url=\"$url/v1\",wire_api=\"responses\",requires_openai_auth=false,supports_websockets=false,stream_idle_timeout_ms=600000}" "$@"
