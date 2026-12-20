# Local Qwen4 with Codex

Run Qwen4-35B-A3B Q4_K_M through a local llama.cpp Responses server. The [llama.cpp fork](https://github.com/jx3yang/llama.cpp/tree/qwen4-codex) lets Codex expose namespaced functions such as subagent tools to the model.

## Build on Linux or WSL2

Install Git, Python 3, curl, CMake, Ninja, a C++ compiler, OpenSSL development headers, the CUDA toolkit including nvcc, cuBLAS and NVML headers, and the Codex CLI. Check GPU access with `nvidia-smi`. The reference build uses GCC 14, CUDA 12.9 and an RTX 5060 Laptop GPU with 8 GB VRAM. On another GPU, set `CUDA_ARCH=native` before building.

```bash
git clone --recurse-submodules https://github.com/jx3yang/qwen4-codex-local.git
cd qwen4-codex-local
./build.sh
./download.sh
./server.sh
```

The parent repository pins an exact llama.cpp commit through a Git submodule. The build initializes a missing submodule, checks the revision and runs test-chat. Changes to either repository’s default branch leave an existing pin intact. The download script verifies three [GGUF shards](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF) totaling 32.9 GB. Keep the files on a fast local SSD. Each shard can resume on a subsequent run. Delete a corrupt partial file before retrying a failed checksum.

In a second terminal, run the launcher from your project directory. Adjust the path for your checkout.

```bash
~/Projects/qwen4-codex-local/codex.sh
```

The server binds to loopback on port 18183 without authentication. Keep it running while using Codex. Set PORT in both shells to change the port. Use `CTX=32768 ./server.sh` to reduce the default 65,536 token window. By default the server uses a single slot, automatic expert caching, lazy embedding reads and reasoning off. The launcher reads the active context size from /props and requests compaction at 60%. It limits individual tool outputs to 2,048 tokens to leave space for multiple results in a single turn. It allows up to six subagents at depth one. These choices trade throughput for memory and can be tuned. Start a fresh Codex session after changing the tool list.

## Solo coding on 8 GiB GPUs

When queue time dominates the dashboard, try a single coding session. Start the server with

```bash
QWEN_SOLO=1 TELEMETRY=1 ./server.sh
```

Then start a fresh `codex.sh` session as above. This profile leaves the default 65,536-token window and one slot in place. It exposes Exa and ordinary functions while filtering out the subagent namespaces so the model cannot queue more agents through those tools. Other clients can still queue requests. Explicit `LLAMA_RESPONSES_NAMESPACES`, slot, context and cache type settings take precedence.

Solo mode uses Q8_0 for keys and values to free GPU memory for frequently used experts. The model weights stay Q4_K_M. Check your coding tests for changes in quality. For a comparison with the same tools and FP16 KV, pass `-ctk f16 -ctv f16`. To restore swarm tools, restart without `QWEN_SOLO` and start a new client.

### Reference benchmark

[Optional RAM expert cache and separate A/B test](benchmarks/2026-12-19/host-cache.md)

[Full before-and-after results, per-request data and reproduction steps](benchmarks/2026-12-19/)

On an RTX 5060 Laptop GPU with 8 GiB VRAM and 10 GiB WSL RAM, run each configuration separately with one slot and 65,536 tokens. Use the following command against each idle server. It replaces the prompt cache.

```bash
python3 llama.cpp/tools/server/telemetry/benchmark.py --pairs 2 --lines 200 --tokens 64
```

| Server settings | Fresh request | Repeated request | Fresh decode |
| --- | ---: | ---: | ---: |
| Default FP16, automatic microbatch (2048) | 16.96 s | 8.40 s | 7.54 tok/s |
| Q8_0 with `-fa on -ub 1024` | 16.98 s | 7.11 s | 8.86 tok/s |
| Q8_0, automatic microbatch (4096) | 12.14 s | 6.94 s | 9.33 tok/s |

These medians cover two synthetic 2,385-token prompts per setting. The repeated runs reused 2,381 tokens. The benchmark uses raw completions and measures neither tool selection nor coding correctness. Q8_0 reduced the estimated context allocation from 1,663 to 918 MiB. Automatic fitting reused compute memory for expert caching during generation. The [community tuning example](https://www.reddit.com/r/LocalLLaMA/comments/1yfjwoa/you_dont_need_strata_to_2x_gen_speed_with_qwen4/) used twice the VRAM. Its fixed placement and memory loading settings can exhaust this machine's memory. MTP failed during context fitting here with both one and three draft tokens.

## Optional expert routing study

[Public HumanEval replay benchmark](benchmarks/2026-12-20/) compares five GPU cache policies and a perfect-foresight reference on eight Qwen3.5 coding traces using Qwen4 expert sizes.

For a future session, after building the pinned fork, run `QWEN_SOLO=1 ./capture-routes.sh` in place of the normal server launcher. Use your usual client. Do not start another copy alongside a running model. The launcher creates a private directory under `.telemetry/` and prints an offline replay command. Copy that command and run it after a graceful server shutdown. The regular launcher leaves capture off by default.

The recorder reserves 4 MiB per enabled cache context and copies existing host-side routing decisions into memory. It saves complete records once at teardown. Forced termination loses the trace. No prompts or completions are recorded, but routing patterns can be sensitive. Keep the file local. Device-only lookups and bulk uploads are absent.

Replay reads the file with Python and compares FIFO, LRU and frequency/recency policies at several GPU cache sizes. It never connects to a server or loads model weights. Results estimate expert uploads. They cannot predict actual latency or SSD traffic. See the [format, capture limits and simulation assumptions](https://github.com/jx3yang/llama.cpp/blob/9f95d67969b85dc6047006738b6f351413d1e852/docs/moe-cache.md#buffered-route-capture-and-offline-replay).

## Concurrent Codex requests on 8 GiB GPUs

For four 32,768-token slots, start the server with the following settings. Restart the Codex client so it reads the new per-slot context. For two slots of the same size use `PARALLEL=2 CTX=65536`.

```bash
TELEMETRY=1 CTX=131072 PARALLEL=4 ./server.sh
```

CTX sets the total context with the default separate KV caches. The launcher also accepts `-np 4` or `--parallel 4`. For totals above 65,536 tokens it selects Q8_0 for both KV caches to leave space for MoE experts. This can affect output quality. Supplying either cache type explicitly disables this automatic selection. More simultaneous requests may improve aggregate throughput while each request takes longer.

The reference model exceeds the reference GPU's memory. By default the launcher sets `LLAMA_REQUIRE_MOE_CACHE=1`, which makes the pinned server exit if expert caching cannot be activated. Try a smaller CTX or close competing GPU workloads. For intentional uncached runs or a GPU that fits the entire model, use `LLAMA_REQUIRE_MOE_CACHE=0`.

## Updating an existing checkout

If you previously built from the patch files, move the old nested checkout aside before initializing the submodule. This preserves any edits. Skip the move if you already have the submodule.

```bash
mv -n llama.cpp llama.cpp.pre-submodule
git pull --ff-only
git submodule update --init --recursive
./build.sh
```

For regular updates, run the last three commands. To inspect the pin, run `git submodule status`. To work on the fork, use a branch in the submodule or a separate clone. After testing and pushing a new fork commit, check it out in the submodule and commit the updated `llama.cpp` entry in this repository.

## Local performance dashboard

Use the pinned build and start the server with request logging enabled. Open the dashboard in a separate shell.

```bash
TELEMETRY=1 ./server.sh
```

```bash
./dashboard.sh
```

Open [localhost:18184](http://127.0.0.1:18184). Restart the dashboard after updating. Its /telemetry/slots endpoint requires the updated server and reads snapshots without submitting inference tasks. Restart the server with telemetry enabled for per-request timings and expert statistics. Use `./dashboard.sh --summary` to summarize the latest requests offline.

The dashboard stores numeric request data and system samples locally under `.telemetry/`, excluded from Git. Prompt and response text are omitted. Request logs are append-only, so archive or remove older runs as needed. Set the same absolute LLAMA_TELEMETRY_FILE in both terminals to separate experiments. The dashboard needs Python 3.10+ and uses nvidia-smi for GPU readings.

### WSL memory traces

Restart the dashboard after updating. Run it in the same WSL distro and user session as the server for per-process readings. After rebuilding the server, start it with TELEMETRY=1 to expose saved prompt and checkpoint sizes. The dashboard flags low available RAM, memory stalls and Linux OOM kills. Each alert level keeps its latest two-minute trace under `.telemetry/`. Run `./dashboard.sh --memory-report` to inspect recent events and samples offline. Use `journalctl -k -b -g 'Out of memory: Killed process'` to identify the victim. [Trace fields and thresholds](https://github.com/jx3yang/llama.cpp/blob/qwen4-codex/tools/server/telemetry/README.md#investigating-wsl2-memory-pressure)

With an idle server, run `python3 llama.cpp/tools/server/telemetry/benchmark.py` to compare fresh and repeated prompts. It replaces the current prompt cache. See the [metric definitions and benchmark guide](https://github.com/jx3yang/llama.cpp/blob/qwen4-codex/tools/server/telemetry/README.md).

## Web search

Ask Codex to “Use web_search_exa to find the official llama.cpp GitHub repository and cite its URL.” The launcher disables the unsupported hosted Responses search tool and registers only [Exa web search](https://exa.ai/mcp) via MCP. No API key is needed within Exa’s free rate limit. Codex connects to Exa at startup and sends search arguments to Exa when the tool runs. Keep private information out of queries. Inference stays local.

The launcher waits for Exa so search is available on the first turn. If Exa is unavailable or you want to skip the integration, use `QWEN_WEB_SEARCH=0 ./codex.sh`.

## Choose tool namespaces

The server launcher allows the Codex subagent namespaces (`multi_agent_v1` and `collaboration`) and `mcp__exa` by default. Plain functions such as shell commands remain available. The Codex launcher also disables connected apps to reduce request size. This filters tool definitions in the Responses prompt. It does not enforce execution permissions.

To opt in to another namespace, include its exact name in the comma-separated list when starting the server. For example, to add goals, run

```bash
LLAMA_RESPONSES_NAMESPACES=multi_agent_v1,collaboration,mcp__exa,goals ./server.sh
```

An empty list disables all namespaced tools. To add a connected app, allow its namespace on the server and pass `-c features.apps=true` to the Codex launcher. Restart the server and start a fresh chat after changing this setting. Running the patched binary directly with the environment variable unset allows all namespaces.

## Check delegation

Run `python3 test_namespaces.py` against an idle patched server to check streamed and non-streamed namespace restoration. The test requests a tool call without executing it.

Ask Codex to “Spawn one subagent with fresh context to answer what 17 times 23 is. Wait for its result and report it. Do not solve this yourself.” Verify a child thread actually appears. Model behavior and sandbox access vary. A single slot queues inference requests. Each child still consumes tokens.

The fork maps a namespace and function to a single name, e.g. `ns_agents___spawn`. It restores declared aliases in Responses output, including streamed events, and handles replayed function calls. Duplicate flattened names are rejected. Only function tools inside namespaces are supported. This does not implement hosted tools or change sandbox permissions.

## Troubleshooting

Run `curl -fsS http://127.0.0.1:18183/health`. A refused connection means the endpoint is unavailable. Check the server terminal and restart it if needed. A large prompt can take minutes to process on the first turn. Check the prompt progress in the server log. Use /compact before the context is nearly full.

For an existing build and weights, set LLAMA_SERVER to the absolute path to your patched binary and MODEL_DIR to the directory containing the three shards.

## Credits

The fork adapts work by Alde Rojas and CanadaOrNaw in [llama.cpp PR 31568](https://github.com/ggml-org/llama.cpp/pull/31568) and [PR 23235](https://github.com/ggml-org/llama.cpp/pull/23235). See LICENSE.llama.cpp. Model weights and third-party binaries are downloaded separately.

### Recovering an oversized conversation

If even a short message triggers `exceed_context_size_error`, exit the affected Codex client and run `./codex.sh resume` from the setup directory or use the launcher's absolute path from your project. Pick the affected session to reload its saved history and the latest launcher settings. This can help when the saved compacted history is smaller than the live request. If the saved history itself is too large, start a new session with a short task summary. Compaction thresholds leave headroom but cannot guarantee that every request fits.
