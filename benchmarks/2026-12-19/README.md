# Qwen4 local inference benchmark · 19 December 2026

**Q8_0 KV with automatic batching cut median fresh request time from 16.96 to 12.14 seconds.** The fixed 1,024 microbatch improved decode speed but took longer to process the prompt, leaving fresh request time about the same as baseline.

## Before and after

Each cell is the median of two runs. Changes are relative to the unrounded baseline. For example, the fresh expert hit rate rose by 9.44 percentage points, a 15.4% relative increase.

| Fresh | Wall (s) | Prefill (s) | Decode (tok/s) | Expert hits (%) | MiB/step |
|---|---:|---:|---:|---:|---:|
| base | 16.96 | 8.50 | 7.54 | 61.43 | 208.30 |
| q8 | 16.98 | 9.81 | 8.86 | 68.81 | 168.42 |
| auto | 12.14 | 5.31 | 9.33 | 70.87 | 157.30 |
| auto vs base | -28.4% | -37.5% | +23.7% | +15.4% | -24.5% |

| Repeated | Wall (s) | Prefill (s) | Decode (tok/s) | Expert hits (%) | MiB/step |
|---|---:|---:|---:|---:|---:|
| base | 8.40 | 0.53 | 8.02 | 63.67 | 196.19 |
| q8 | 7.11 | 0.48 | 9.52 | 71.30 | 155.00 |
| auto | 6.94 | 0.56 | 9.90 | 73.61 | 142.49 |
| auto vs base | -17.4% | +6.4% | +23.5% | +15.6% | -27.4% |

[All 12 requests](requests.csv) combine client timings with the corresponding server decode counters in request order. Run `python3 benchmarks/2026-12-19/summarize.py` from the repo root to regenerate both tables offline.

Wall time covers the full local HTTP request. Prefill and decode speed come from server timings. Expert hits measure decode cache hits divided by hits plus misses. MiB/step measures direct expert reads during decode divided by 63 steps because prefill produces the first of 64 tokens. This counter excludes prefill and other disk traffic.

## Experiment design

- NVIDIA GeForce RTX 5060 Laptop GPU, 8 GiB VRAM, 16 GiB system RAM, WSL2 capped at 10 GiB with 32 GiB swap. The fitter reported 7,033 MiB free for each configuration.
- Qwen4-35B-A3B Q4_K_M, CUDA, direct expert reads, one slot, 65,536-token context, reasoning off. The server reported build [739a50d](https://github.com/jx3yang/llama.cpp/commit/739a50dab022b328fb38fb0d6e7c05f07991efe0). The launcher pin at [872a16e](https://github.com/jx3yang/qwen4-codex-local/commit/872a16e) differs from that build only in dashboard HTML and telemetry documentation.
- Each configuration started a separate server in the order below. The first request counted. No warmup, randomized order or OS cache flush was performed.
- The [benchmark client](https://github.com/jx3yang/llama.cpp/blob/739a50d/tools/server/telemetry/benchmark.py) used two indexed Python-like prompts of 200 assignment lines each, temperature 0, seed 42, 64 output tokens and EOS ignored. Each fresh request processed 2,385 tokens with prompt reuse disabled. Its immediate repeat reused 2,381 tokens and processed four.

| Config | KV | Flash attention | Microbatch | Context estimate (MiB) | Dedicated expert budget (MiB) |
|---|---|---|---:|---:|---:|
| base | FP16 | default | auto → 2,048 | 1,663 | 1,105 |
| q8 | Q8_0 | on | fixed 1,024 | 918 | 2,032 |
| auto | Q8_0 | default | auto → 4,096 | 918 | 1,136 |

The fitter also reported 528 MiB of reusable compute buffers for experts during baseline generation and 1,128 MiB for auto. Available GPU memory can change the chosen microbatch.

## Reproduce from the repository root

After building and downloading the model per the [setup instructions](../../README.md), start one configuration at a time in terminal one. Stop it with Ctrl-C after each benchmark finishes. Use a dedicated idle port because this replaces the server's prompt cache.

```bash
export PORT=18212 TELEMETRY=1 CTX=65536 PARALLEL=1 QWEN_SOLO=0
LLAMA_TELEMETRY_FILE="$PWD/.telemetry/base.jsonl" ./server.sh
LLAMA_TELEMETRY_FILE="$PWD/.telemetry/q8.jsonl" ./server.sh -ctk q8_0 -ctv q8_0 -fa on -ub 1024
LLAMA_TELEMETRY_FILE="$PWD/.telemetry/auto.jsonl" ./server.sh -ctk q8_0 -ctv q8_0
```

In terminal two, run once per configuration after the server is ready. Save each output alongside its matching telemetry file. Telemetry appends to existing files.

```bash
python3 llama.cpp/tools/server/telemetry/benchmark.py --port 18212 --pairs 2 --lines 200 --tokens 64
```

## Limits

These short sequential trials compare entire configurations. KV precision and microbatch size changed together. With only two pairs per setting, run order and cache state could affect the result. The raw completion endpoint bypasses Codex tools. The auto run used the same KV settings as solo mode. Solo mode was separately checked for startup. This experiment cannot establish a reduction in agent queue time, full-window performance or coding accuracy.

Two additional draft-MTP startup attempts with one and three draft tokens failed during context fitting. The cache guard stayed enabled. Neither produced timing samples.
