"""Replay fixed public HumanEval decode routes using a Qwen4 Q4_K_M cache layout."""
import argparse
import csv
import hashlib
import heapq
import json
from pathlib import Path
import runpy
import struct
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
REPLAY = HERE.parents[1] / "llama.cpp/scripts/moe-cache-replay.py"
BASE = ("https://huggingface.co/datasets/FungAI-api/moe-expert-traces/resolve/"
        "a76fedea03fcf2ecb08f3ce266271b4af746ff50/data/qwen-35-35B/")
LAYERS, EXPERTS, TOP, TENSOR = 40, 256, 8, 589824


def convert(source, target):
    size = LAYERS * EXPERTS * 3 * TENSOR
    steps = 0
    with source.open("rb") as f, target.open("wb") as out:
        out.write(struct.pack("<4s6I40I2d3QI3Q", b"MCT1", LAYERS, TOP, 1, 0, EXPERTS, LAYERS,
                              *range(LAYERS), 1., 1., size, size, 256, 3, TENSOR, TENSOR, TENSOR))
        for i, line in enumerate(f):
            row = json.loads(line)
            phases = row["tokens"]["phase"]
            if i == 0 and phases and set(phases) == {"prefill"}:
                continue
            if row["forward"] != i or phases != ["decode"] or len(row["layers"]) != LAYERS:
                raise ValueError(f"Unexpected forward pass {i} in {source}")
            for layer, item in enumerate(row["layers"]):
                ids, = item["experts"]
                if (item["layer"] != layer or len(ids) != TOP or len(set(ids)) != TOP
                        or min(ids) < 0 or max(ids) >= EXPERTS):
                    raise ValueError(f"Invalid layer {layer} at forward {i}")
                out.write(struct.pack("<11i", layer, TOP, TOP, *ids))
            steps += 1
    return steps


def future_misses(records, slots):
    """Evict the resident expert used farthest in the future, protecting the whole selection."""
    following = {}
    next_steps = []
    for step in reversed(range(len(records))):
        layer, _, ids = records[step]
        next_steps.append([following.get((layer, e), len(records)) for e in ids])
        for expert in ids:
            following[layer, expert] = step

    resident = {}
    heap = []
    misses = 0
    for (layer, _, ids), future in zip(records, reversed(next_steps)):
        if len(ids) > slots:
            raise ValueError("Selected experts must fit together")
        # Temporarily remove hits so they cannot be evicted during this lookup.
        selected = [(layer, e) for e in ids]
        for key in selected:
            if resident.pop(key, None) is None:
                misses += 1
        while len(resident) + len(ids) > slots:
            neg_step, key = heapq.heappop(heap)
            if resident.get(key) == -neg_step:
                del resident[key]
        for key, step in zip(selected, future):
            resident[key] = step
            heapq.heappush(heap, (-step, key))
    return misses


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path, help="directory for downloaded source files")
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    engine = runpy.run_path(str(REPLAY))
    writer = None
    for line in (HERE / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split()
        source = args.cache / name
        if not source.exists():
            subprocess.run(["curl", "-fsSL", "--retry", "2", "--max-time", "180",
                            "--max-filesize", "75000000", "-o", source, BASE + name], check=True)
        with source.open("rb") as f:
            actual = hashlib.file_digest(f, "sha256").hexdigest()
        if actual != digest:
            raise ValueError(f"Checksum mismatch for {source}")
        with tempfile.TemporaryDirectory() as work:
            target = Path(work) / "routes.mct"
            steps = convert(source, target)
            trace = engine["load"](target)
        for budget in (1136, 2264):
            for policy in ("fifo", "lru", "crf32", "crf128", "crf512"):
                result = engine["simulate"](trace, budget, policy)
                if result["lookups"] != steps * LAYERS * TOP or result["bypassed"]:
                    raise ValueError(f"Incomplete simulation for {source}")
                row = dict(source=name, steps=steps, **result)
                if writer is None:
                    writer = csv.DictWriter(sys.stdout, row.keys(), lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
            slots = engine["tune"]["n_slots_of"](trace[1][0], budget, 0, TOP)
            misses = future_misses(trace[2], slots)
            lookups = steps * LAYERS * TOP
            writer.writerow(dict(source=name, steps=steps, mib=budget, policy="oracle",
                                 records=len(trace[2]), bypassed=0, lookups=lookups, misses=misses,
                                 hit_pct=round(100*(1-misses/lookups), 3),
                                 upload_mib=round(misses * 3*TENSOR / 2**20, 3)))
            sys.stdout.flush()


if __name__ == "__main__":
    main()
