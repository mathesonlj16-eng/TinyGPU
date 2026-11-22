"""Print per-process throughput and whole-device sampled peak from one result directory."""
import csv
import json
from pathlib import Path
import sys

print("run,pp256_tps,tg64_tps,sampled_peak_MiB,initial_MiB")
for run in sorted(Path(sys.argv[1]).glob("*-*")):
    if (run / "exit.txt").read_text().strip() != "0":
        raise ValueError(f"failed run {run}")
    rows = json.loads((run / "stdout.json").read_text())
    rates = {row["n_prompt"]: row["avg_ts"] for row in rows}
    with (run / "gpu.csv").open() as stream:
        samples = [int(row[1]) for row in list(csv.reader(stream))[1:] if len(row) == 6 and row[1].strip().isdigit()]
    print(f"{run.name},{rates[256]:.3f},{rates[0]:.3f},{max(samples) if samples else ''},{samples[0] if samples else ''}")
