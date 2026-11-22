"""Run from the tinygpu root in WSL. Each invocation creates a fresh result set."""
import argparse
import datetime
import json
import os
from pathlib import Path
import shlex
import subprocess
import time

p = argparse.ArgumentParser()
p.add_argument("--profile", action="store_true")
args = p.parse_args()
stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
out = Path("profiling" if args.profile else "results") / stamp
out.mkdir()
cache = Path(os.getenv("TINYGPU_CACHE", Path.home() / ".cache/tinygpu"))
bench = cache / "llama.cpp/build132/bin/llama-bench"
common = [str(bench), "-m", "models/Qwen3.5-2B-Q4_K_M.gguf", "-t", "8",
          "-b", "256", "-ub", "128", "-fa", "off", "-r", "1", "-o", "json", "-v"]
placements = {"cpu": ["-ngl", "0", "-dev", "none", "-nopo", "1"],
              "partial": ["-ngl", "12"], "full": ["-ngl", "999"]}
orders = [["cpu", "partial", "full"], ["partial", "full", "cpu"], ["full", "cpu", "partial"]]
if args.profile:
    orders = [["full"]]
for block, order in enumerate(orders, 1):
    for placement in order:
        path = out / f"{block}-{placement}"
        path.mkdir()
        cmd = ["taskset", "-c", "0,2,4,6,8,10,12,14"] + common + placements[placement]
        cmd += ["-p", "0" if args.profile else "256", "-n", "64"]
        if args.profile:
            cmd = ["nsys", "profile", "--trace=cuda,nvtx", "--sample=none",
                   "--cpuctxsw=none", "--cuda-graph-trace=node", "-o", str(path / "trace")] + cmd
        (path / "command.txt").write_text(shlex.join(cmd) + "\n")
        with (path / "gpu.csv").open("w") as gpu, (path / "telemetry.err").open("w") as err:
            monitor = subprocess.Popen(["nvidia-smi",
                "--query-gpu=timestamp,memory.used,utilization.gpu,temperature.gpu,clocks.sm,power.draw",
                "--format=csv,nounits", "-lms", "200"], stdout=gpu, stderr=err)
            try:
                time.sleep(1)
                with (path / "stdout.json").open("w") as stdout, (path / "stderr.log").open("w") as stderr:
                    result = subprocess.run(cmd, stdout=stdout, stderr=stderr)
                (path / "exit.txt").write_text(str(result.returncode))
                result.check_returncode()
            finally:
                monitor.terminate()
                monitor.wait()
        if not args.profile:
            rows = json.loads((path / "stdout.json").read_text())
            assert sorted((r["n_prompt"], r["n_gen"]) for r in rows) == [(0, 64), (256, 0)]
        time.sleep(5)
