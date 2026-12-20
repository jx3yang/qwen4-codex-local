# Public coding traces for cache replay · 20 December 2026

Use these results to shortlist eviction policies for testing on Qwen4. **The routes come from Qwen3.5-35B-A3B on HumanEval.** They share the local model's routing dimensions. The learned routing patterns, workload and numerical precision can differ.

## Data and method

- [FungAI-api expert traces](https://huggingface.co/datasets/FungAI-api/moe-expert-traces/tree/a76fedea03fcf2ecb08f3ce266271b4af746ff50/data/qwen-35-35B), files `humaneval_p00.jsonl` through `humaneval_p07.jsonl`, in order. [Dataset description and licensing](https://huggingface.co/datasets/FungAI-api/moe-expert-traces). The inputs remain local. [SHA-256 checksums](SHA256SUMS) pin the downloads.
- Each file starts with an empty simulated GPU cache. Skip the initial prefill and replay every single-token decode step in recorded order. Each step has 40 layers selecting eight distinct IDs each from 256 experts. The converter validates the layout and writes temporary MCT1 input. Across eight files there are 4,460 steps and 1,427,200 lookups per configuration.
- The layout uses the local Qwen4 Q4_K_M GGUF's gate, up and down tensors of 589,824 bytes each per expert. Each miss costs 1.6875 MiB of modeled GPU uploads. One cache group approximates 1,136 MiB dedicated and 2,264 MiB including borrowed buffers. These budgets approximate the [local configuration](../2026-12-19/). The simulation omits CPU computation of misses, RAM cache hits, physical disk traffic and dynamic bank splits.
- Compare FIFO, LRU and three combined recency/frequency (CRF) half-lives in tokens. CRF128 is the reference. The oracle knows the future and evicts experts with the most distant next use while retaining each layer's full current selection. It provides a theoretical comparison for this cache model. A real server cannot know those future accesses.
- Hit rates pool lookups across files. Uploads per step divide total modeled bytes by total steps. The last column counts individual files where the candidate made fewer misses than CRF128. See [all 96 results](results.csv).

## Reproduce

From the repository root with the pinned submodule initialized, Python 3.11+ and curl installed, run the following commands. The first command downloads about 149 MB once. The Python replay uses one CPU process. No model weights, GPU or running server are needed.

```bash
cd benchmarks/2026-12-20
mkdir -p ../../.telemetry
python3 replay.py ../../.telemetry/public-humaneval > ../../.telemetry/public-replay.csv
cmp results.csv ../../.telemetry/public-replay.csv
python3 summarize.py
python3 test_replay.py
```

The summary reads the checked-in CSV and requires no downloads. The test compares the oracle with exhaustive enumeration on 10,000 short sequences.

## Results

### 1136 MiB

| Policy | Hit rate | Upload MiB/step | Fewer misses than CRF128 (samples) |
|---|---:|---:|---:|
| fifo | 35.36% | 349.03 | 0/8 |
| lru | 40.47% | 321.45 | 0/8 |
| crf32 | 44.86% | 297.75 | 7/8 |
| crf128 | 44.65% | 298.91 | 0/8 |
| crf512 | 44.45% | 299.99 | 0/8 |
| oracle | 63.88% | 195.05 | 8/8 |

### 2264 MiB

| Policy | Hit rate | Upload MiB/step | Fewer misses than CRF128 (samples) |
|---|---:|---:|---:|
| fifo | 52.34% | 257.39 | 0/8 |
| lru | 56.73% | 233.67 | 0/8 |
| crf32 | 59.62% | 218.07 | 5/8 |
| crf128 | 59.59% | 218.23 | 0/8 |
| crf512 | 59.38% | 219.36 | 0/8 |
| oracle | 76.34% | 127.74 | 8/8 |

At 2,264 MiB, shortening the half-life to 32 tokens saved less than 0.1% of modeled upload volume. The oracle saved 41.5%. The large oracle gap motivates testing predictions of future reuse, but the achievable saving is unknown. Keep the existing policy until local Qwen4 routes and timed tests support a change.
