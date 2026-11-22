import csv
import json
import sqlite3
from collections import Counter
from pathlib import Path
from statistics import mean, median

base = Path("phase3/profiles")
rows = []
def inventory(db):
    with sqlite3.connect(db) as c:
        return Counter(c.execute("""SELECT s.value,k.gridX,k.gridY,k.gridZ,k.blockX,k.blockY,k.blockZ
            FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.shortName"""))
for campaign in sorted(p for p in base.iterdir() if p.is_dir()):
    orders = json.loads((campaign/"orders.json").read_text())
    for pair,order in enumerate(orders,1):
        time = []
        counts = []
        for label in ("baseline","rowpair"):
            p=campaign/f"{pair}-{label}"
            with (p/"target.csv").open() as f:
                launches = list(csv.DictReader(f))
            assert len(launches)==65
            time.append(mean((int(r["end"])-int(r["start"]))/1e6 for r in launches[1:]))
            counts.append(inventory(Path.home()/".cache/tinygpu/phase3"/campaign.name/(p.name+".sqlite")))
        a,b=counts
        assert a-b == Counter({("mul_mat_vec_q",248320,1,1,32,2,1):65})
        assert b-a == Counter({("q6_k_row_pair",124160,1,1,32,2,1):65})
        rows.append((campaign.name,pair,order[0],*time,100*(time[1]/time[0]-1)))
with (base/"pairs.csv").open("w") as f:
    w=csv.writer(f)
    w.writerow(("campaign","pair","first","baseline_mean_ms","rowpair_mean_ms","paired_change_pct"))
    w.writerows(rows)
print("pairs",len(rows),"medians baseline ms, rowpair ms, paired %",*[median(r[i] for r in rows) for i in (3,4,5)])
print("pairs with faster kernel",sum(r[4]<r[3] for r in rows))
