"""Print the comparison tables from the saved synthetic measurements."""
import csv
from pathlib import Path
from statistics import median


def metrics(row):
    hits = int(row["hits"])
    steps = int(row["generated"]) - 1
    return (float(row["wall_ms"]) / 1000, float(row["prefill_ms"]) / 1000,
            float(row["decode_tps"]), 100 * hits / (hits + int(row["misses"])),
            int(row["direct_read_bytes"]) / 2**20 / steps)


with Path(__file__).with_name("requests.csv").open(newline="") as source:
    records = list(csv.DictReader(source))

for reuse, label in [("False", "Fresh"), ("True", "Repeated")]:
    print(f"| {label} | Wall (s) | Prefill (s) | Decode (tok/s) | Expert hits (%) | MiB/step |")
    print("|---|---:|---:|---:|---:|---:|")
    for config in ("base", "q8", "auto"):
        rows = [r for r in records if r["config"] == config and r["reuse"] == reuse]
        if sorted(r["pair"] for r in rows) != ["0", "1"]:
            raise ValueError(f"Expected two pairs for {config} / {label}")
        values = [median(column) for column in zip(*map(metrics, rows))]
        if config == "base":
            baseline = values
        print(f"| {config} | " + " | ".join(f"{x:.2f}" for x in values) + " |")
    change = [100 * (x / b - 1) for x, b in zip(values, baseline)]
    print("| auto vs base | " + " | ".join(f"{x:+.1f}%" for x in change) + " |\n")
