"""Compute lookup-weighted results and check that all 96 trials completed."""
import csv
from pathlib import Path

with Path(__file__).with_name("results.csv").open() as stream:
    rows = list(csv.DictReader(stream))
policies = ("fifo", "lru", "crf32", "crf128", "crf512", "oracle")
files = [f"humaneval_p{i:02}.jsonl" for i in range(8)]
if len(rows) != 96:
    raise ValueError("Expected eight samples at two budgets and six policies")
for budget in (1136, 2264):
    print(f"\n{budget} MiB")
    print("| Policy | Hit rate | Upload MiB/step | Fewer misses than CRF128 (samples) |")
    print("|---|---:|---:|---:|")
    results = {}
    for policy in policies:
        subset = [r for r in rows if int(r["mib"]) == budget and r["policy"] == policy]
        if sorted(r["source"] for r in subset) != files:
            raise ValueError("Missing or duplicate samples")
        for r in subset:
            if int(r["lookups"]) != int(r["steps"])*320 or int(r["bypassed"]):
                raise ValueError("Unexpected expert count or bypass")
        results[policy] = {r["source"]: int(r["misses"]) for r in subset}
    steps = sum(int(r["steps"]) for r in subset)
    for policy, counts in results.items():
        missing = sum(counts.values())
        wins = sum(counts[f] < results["crf128"][f] for f in files)
        print(f"| {policy} | {100*(1-missing/(steps*320)):.2f}% | {1.6875*missing/steps:.2f} | {wins}/8 |")
