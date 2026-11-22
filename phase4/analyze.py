import csv
import json
from pathlib import Path
import statistics as st
import sys
root=Path(sys.argv[1])
ref=json.loads((root/"reference-ids.json").read_text())
orders=json.loads((root/"orders.json").read_text())
def parse(p):
    cases={}
    with (p/"steps.csv").open() as f:
        for r in csv.DictReader(f):
            if r.get("step","") and r["step"].isdigit():
                cases.setdefault(r["case"],[]).append(r)
    assert {k:[int(r["id"]) for r in v] for k,v in cases.items()}==ref,p
    assert (p/"exit.txt").read_text()=="0"
    return cases
rows=[]
checks=[]
for group in ("diagnostic","profile","normal"):
    for p in sorted((root/group).iterdir()):
        pair,mode=p.name.split("-")
        with (p/"gpu.csv").open() as f:
            peaks=[int(r[1]) for r in list(csv.reader(f))[1:] if len(r)==5 and r[1].strip().isdigit()]
        for case,rs in parse(p).items():
            n=len(rs)
            assert n==int(case.split("-")[-1])
            textfile=p/(case+".txt")
            same_text=textfile.read_bytes()==(root/"diagnostic"/"1-cpu"/textfile.name).read_bytes()
            assert same_text and all(r["eog"]=="0" for r in rs)
            assert "offloaded 25/25" in (p/"stderr.log").read_text()
            checks.append((group,p.name,case,n,"identical","identical"))
            elapsed=float(rs[-1]["total_ms"])
            it=[float(r["token_ms"]) for r in rs[1:]]
            rows.append(dict(group=group,pair=int(pair),mode=mode,case=case,n=n,tps=1000*n/elapsed,
                ms_per_token=elapsed/n,ttft_ms=float(rs[0]["token_ms"]),itl_ms=st.mean(it),
                itl_p95_ms=sorted(it)[int(0.95*(len(it)-1))],sample_wall_ms=st.mean(float(r["sample_wall_ms"]) for r in rs[1:]),
                sample_thread_ms=st.mean(float(r["sample_thread_ms"]) for r in rs[1:]),peak_MiB=max(peaks)))
with (root/"individual.csv").open("w") as f:
    w=csv.DictWriter(f,rows[0].keys()); w.writeheader(); w.writerows(rows)
with (root/"correctness.csv").open("w") as f:
    w=csv.writer(f); w.writerow(("group","process","case","tokens","ids_vs_reference","text_vs_reference")); w.writerows(checks)
print("Token IDs identical for every process and profile;",{k:len(v) for k,v in ref.items()})
for case in ref:
    sub=[r for r in rows if r["group"]=="normal" and r["case"]==case]
    print(case)
    vals={}
    for m in ("cpu","gpu"):
        vals[m]=sorted((r for r in sub if r["mode"]==m),key=lambda r:r["pair"])
        print(m,{k:round(st.median(r[k] for r in vals[m]),4) for k in ("tps","ms_per_token","ttft_ms","itl_ms","itl_p95_ms","peak_MiB")})
    d=[100*(b["tps"]/a["tps"]-1) for a,b in zip(vals["cpu"],vals["gpu"])]
    print("median paired %, 97.85% sign interval, GPU wins",st.median(d),sorted(d)[1],sorted(d)[-2],sum(x>0 for x in d))
    print("median % CPU-first / GPU-first",*[st.median(x for x,o in zip(d,orders) if o[0]==m) for m in ("cpu","gpu")])
    print("post-sync sampling wall / thread ms",[(r["mode"],r["sample_wall_ms"],r["sample_thread_ms"]) for r in rows if r["case"]==case and r["group"]=="diagnostic"])

