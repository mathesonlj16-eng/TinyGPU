import csv
import json
import statistics as st
import sys
from pathlib import Path

group = Path(sys.argv[1])
rows = []
for pair in range(1,11):
    for label in ("baseline","four"):
        p = group/f"{pair}-{label}"
        assert (p/"exit.txt").read_text().strip() == "0"
        assert "offloaded 25/25 layers" in (p/"stderr.log").read_text()
        metrics = json.loads((p/"stdout.json").read_text())
        pp,tg = (r["avg_ts"] for r in metrics)
        assert [(r["n_prompt"],r["n_gen"]) for r in metrics] == [(256,0),(0,64)]
        with (p/"gpu.csv").open() as f:
            samples = [int(r[1]) for r in list(csv.reader(f))[1:] if len(r)==6 and r[1].strip().isdigit()]
        rows.append((pair,label,pp,tg,max(samples)))
with (group/"individual.csv").open("w") as f:
    w=csv.writer(f)
    w.writerow(("pair","variant","PP256_tps","TG64_tps","device_peak_MiB"))
    w.writerows(rows)
for i,label in enumerate(("baseline","four")):
    for col,name in [(2,"PP256"),(3,"TG64"),(4,"MiB")]:
        v=[r[col] for r in rows[i::2]]
        print(label,name,"median, min, max, sample SD",st.median(v),min(v),max(v),st.stdev(v))
d=[b[3]-a[3] for a,b in zip(rows[::2],rows[1::2])]
# Distribution-free two-sided sign interval for the median, coverage 1-2*(1+10)/1024.
print("paired TG64 differences",d)
print("paired median and 97.85% sign interval",st.median(d),sorted(d)[1],sorted(d)[-2])
