# RAM cache for Qwen4 expert reads

The GPU expert cache still runs first. When it misses, the direct I/O workers can now copy a matching slice of model weights from RAM into an existing GPU staging buffer. Bulk prompt uploads bypass the new cache. The model and KV precision stay the same.

## Try it

After rebuilding the pinned fork, start one server from the repository root.

```bash
LLAMA_MOE_HOST_CACHE_MIB=2048 QWEN_SOLO=1 TELEMETRY=1 ./server.sh -lv 4
```

Check the startup log for `host expert cache` and the shutdown log for `host cache`. The request is capped at one third of available host memory at startup. The cache uses ordinary RAM. Leave room for tools and the OS, especially on WSL. Omit the variable or set it to zero to disable it. Solo mode was used for the comparison and is optional.

## Method

Use the [same two prompt pairs](README.md) with the same Q4_K_M model, Q8_0 KV, 65,536 context, one slot and automatic microbatch of 4,096. Start a new server for each setting. Test 2,048 MiB first and zero second. Run the following in another terminal after each server is ready.

```bash
python3 llama.cpp/tools/server/telemetry/benchmark.py --pairs 2 --lines 200 --tokens 64
```

For this run a local copy of the client also saved the generated text for comparison after each timed HTTP call. Both configurations ran the same rebuilt server binary. The [measurements](host-cache.csv) combine client timings with decode counters from the corresponding telemetry rows. Wall time excludes startup. Divide decode direct read bytes by 63 to get bytes per generation step. The direct read counter tracks requested payload, excluding alignment overhead.

## Results

| Metric | Disabled | 2 GiB RAM cache |
|---|---:|---:|
| Fresh median wall time | 11.84 s | 11.59 s |
| Repeated median wall time | 6.62 s | 5.85 s |
| Fresh median decode | 9.38 tok/s | 9.83 tok/s |
| Repeated median decode | 10.23 tok/s | 11.55 tok/s |
| Fresh median direct reads per step | 157.30 MiB | 130.39 MiB |
| Repeated median direct reads per step | 142.49 MiB | 111.25 MiB |
| Total direct reads during decode | 36.89 GiB | 29.73 GiB |
| Total wall time for four requests | 36.92 s | 34.89 s |

The four generated strings matched byte for byte across configurations. The cache reduced decode reads by 19.4% and total wall time by 5.5% in this small test. An initial design that replaced a slot on every collision slowed fresh requests in an exploratory run. The committed implementation replaces on every eighth competing successful miss to reduce memory traffic.

Two samples per condition and a fixed run order leave timing uncertainty, especially for fresh prompts. The workload repeats the same code pattern. Results may change with unrelated prompts, concurrent sessions, background memory pressure or longer contexts. The comparison does not measure correctness on real coding tasks.
