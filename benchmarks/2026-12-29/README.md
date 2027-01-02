# Qwen4 on native Windows, December 28-29, 2026

RTX 5060 Laptop 8 GB, 16 GB system RAM, NVIDIA 610.91. Two short Python prompts, each immediately repeated. One request at a time on localhost, 32,768 context ceiling, temperature zero, thinking disabled, non-streaming. Each prompt used 43 tokens and every answer hit the 64-token cap. Times exclude startup and include prefill. Decode rates come from server logs. All four columns of request times are in seconds.

| Setup | Merge | Repeat | Unique | Repeat | Total s | Decode tok/s in order |
|---|---:|---:|---:|---:|---:|---|
| llama.cpp 9f95d67 Q4_K_M | 34.544 | 19.602 | 23.170 | 13.888 | 91.205 | 3.14, 3.73, 3.80, 4.93 |
| Basalt 0.12.0 STQ 2.0, speculation off | 6.039 | 2.807 | 5.265 | 3.240 | 17.351 | 20.0, 24.6, 21.7, 21.0 |
| Basalt STQ 2.0, MTP | 6.142 | 2.682 | 4.647 | 2.637 | 16.108 | 19.6, 25.6, 22.7, 26.2 |
| Basalt MTP launcher recheck | 5.136 | 2.454 | 3.932 | 2.447 | 13.970 | 21.4, 28.3, 27.8, 28.2 |

The first MTP run completed the four requests 5.66 times as fast as the llama.cpp run. Quantization, background activity and file cache state differed. Downloads were active during the llama.cpp run. MTP saved 7.2% over speculation off in the first comparison, smaller than the variation between MTP runs. A longer test with interleaved runs would help isolate that effect. The prompts do not exercise full context or Codex tool calls. In a separate 256-token test, MTP produced a complete stable_unique function in 144 tokens. Its three self-provided doctests passed after review.

## Reproduce

Use one server at a time. With CUDA 13 cuBLAS on PATH and Python dependencies installed from the [Basalt release](https://github.com/jesdga95/basalt/releases/tag/v0.12.0), set $pack to the [2.000 bpw 6GB-8GB pack](https://huggingface.co/florian862-art/Qwen4-35B-A3B-STQ-Basalt). Verified SHA-256 41ad456ae5041dcb445e7176f10ad5f04c5b05e569d8eaa1a2ee0eee07662985.

```powershell
basalt.exe serve $pack --alias qwen4 --kv int8 --max-context 32768 --ram-reserve-mib 768 --drafter mtp --prefill 256 --expert-cache 2048 --ple-io direct --max-running 1 --host 127.0.0.1 --port 18212
```

For the other Basalt run replace --drafter mtp with --spec 0. The default startup guard stopped loading below 1024 MiB free. The 768 MiB process reserve leaves little headroom. Keep more memory available when possible. The engine reads uncached experts from SSD.

For the fork set $model to the first GGUF shard.

```powershell
$env:LLAMA_REQUIRE_MOE_CACHE = '1'
llama-server.exe -m $model -a qwen4 --moe-cache-fit --lazy-mode on --no-warmup --no-mmproj -c 32768 -np 1 -ctk q8_0 -ctv q8_0 --reasoning off --host 127.0.0.1 --port 18212
```

From this folder run `python bench.py basalt` or `python bench.py llama` in a second terminal after loading. The client prints elapsed time and end-to-end throughput. Read decode speed separately from the server logs.

## SSD streaming comparison, January 1, 2027

Same hardware, Basalt pack and bench.py workload as above. Run DFlash 2 first, then restart with mtp in place of dflash2. The command below uses a 2048-slot GPU expert cache and caps the host expert copy at 0.05 GiB. DFlash reported 8192 experts (6.1 GiB) on SSD. Direct PLE reads are separate from expert streaming.

```powershell
basalt.exe serve $pack --alias qwen4 --kv int8 --max-context 32768 --ram-reserve-mib 768 --drafter dflash2 --resident-budget-gib 0.05 --prefill 256 --expert-cache 2048 --ple-io direct --max-running 1 --host 127.0.0.1 --port 18212
```

| Drafter | Merge s | Repeat s | Unique s | Repeat s | Total s | Decode tok/s in order |
|---|---:|---:|---:|---:|---:|---|
| DFlash 2 | 6.601 | 3.432 | 5.202 | 2.743 | 17.978 | 14.3, 18.9, 18.8, 23.6 |
| MTP | 4.842 | 2.292 | 3.260 | 1.746 | 12.140 | 20.7, 30.1, 33.7, 39.7 |

One run per configuration. MTP took 32% less time. OS caches may have favored the second run. Longer contexts and coding quality remain untested.
