"""Run in WSL from the project root. Each subprocess loads a fresh model."""
import csv
import datetime
import json
import os
from pathlib import Path
import random
import shlex
import subprocess
import time

root=Path.cwd()
out=root/"phase4"/datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
out.mkdir()
cache=Path.home()/".cache/tinygpu"
lib=cache/"llama.cpp/build132/bin"
model=root/"models/Qwen3.5-2B-Q4_K_M.gguf"
orders=[("cpu","gpu"),("gpu","cpu")]*5
random.Random(47075).shuffle(orders)
(out/"orders.json").write_text(json.dumps(orders))
def run(group,number,mode):
    path=out/group/f"{number}-{mode}"
    path.mkdir(parents=True)
    cmd=["taskset","-c","0,2,4,6,8,10,12,14",str(cache/"phase4/generate"),str(model),mode,
         "sync" if group=="diagnostic" else "normal"]
    if group=="profile":
        cmd=["nsys","profile","--trace=cuda,nvtx","--sample=none","--cpuctxsw=none",
             "--cuda-graph-trace=node","-o","trace"]+cmd
    env=dict(os.environ,LD_LIBRARY_PATH=str(lib))
    (path/"command.txt").write_text(shlex.join(["env",f"LD_LIBRARY_PATH={lib}"]+cmd))
    with (path/"gpu.csv").open("w") as gpu, (path/"telemetry.err").open("w") as err:
        monitor=subprocess.Popen(["nvidia-smi","--query-gpu=timestamp,memory.used,temperature.gpu,clocks.sm,power.draw","--format=csv,nounits","-lms","200"],stdout=gpu,stderr=err)
        try:
            time.sleep(1)
            with (path/"steps.csv").open("w") as stdout,(path/"stderr.log").open("w") as stderr:
                proc=subprocess.run(cmd,env=env,cwd=path,stdout=stdout,stderr=stderr)
            (path/"exit.txt").write_text(str(proc.returncode))
            proc.check_returncode()
        finally:
            monitor.terminate()
            monitor.wait()
    seq={}
    for r in csv.DictReader((path/"steps.csv").open()):
        if r.get("step","") and r["step"].isdigit():
            seq.setdefault(r["case"],[]).append(int(r["id"]))
    assert len(seq)==4, (path,seq.keys())
    time.sleep(4)
    return seq

reference=None
for group,schedule in [("diagnostic",[("cpu","gpu")]),("profile",[("gpu","cpu")]),("normal",orders)]:
    for i,order in enumerate(schedule,1):
        for mode in order:
            seq=run(group,i,mode)
            if reference is None:
                reference=seq
                (out/"reference-ids.json").write_text(json.dumps(seq))
            if seq!=reference:
                raise ValueError(f"token mismatch in {group}/{i}-{mode}")
