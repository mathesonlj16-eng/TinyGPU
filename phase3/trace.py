"""Export Nsight reports into the Linux cache and write target launch evidence."""
import csv
from pathlib import Path
import sqlite3
import statistics
import subprocess
import sys

group = Path(sys.argv[1])
cache = Path.home()/".cache/tinygpu/phase3"/group.name
cache.mkdir(exist_ok=True)
sql = """SELECT k.start,k.end,k.gridX,k.gridY,k.gridZ,k.blockX,k.blockY,k.blockZ,
k.registersPerThread,k.staticSharedMemory,k.dynamicSharedMemory,s.value
FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.demangledName
WHERE (k.gridX=248320 AND s.value LIKE '%mul_mat_vec_q<%') OR s.value LIKE '%q6_k_row_pair%' ORDER BY k.start"""
for trace in sorted(group.glob("*/trace.nsys-rep")):
    db = cache/(trace.parent.name+".sqlite")
    if not db.exists():
        subprocess.run(["nsys","export","--type=sqlite","-o",str(db),str(trace)],check=True)
    with sqlite3.connect(db) as con:
        cur = con.execute(sql)
        rows = cur.fetchall()
        assert len(rows)==65
        variant = trace.parent.name.endswith("-rowpair")
        grid = 124160 if variant else 248320
        symbol = "q6_k_row_pair" if variant else "mul_mat_vec_q<"
        assert all(r[2:8] == (grid,1,1,32,2,1) and symbol in r[11] for r in rows)
        with (trace.parent/"target.csv").open("w") as f:
            w=csv.writer(f)
            w.writerow([c[0] for c in cur.description])
            w.writerows(rows)
        times=[(r[1]-r[0])/1e6 for r in rows[1:]]
        print(trace.parent.name, "steady mean / median ms",statistics.mean(times),statistics.median(times),
              "registers/thread, static/dynamic shared bytes",rows[0][8:11])
