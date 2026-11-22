"""Attribute completed GPU activities and API calls to synchronized generation ranges."""
import csv
from pathlib import Path
import sqlite3
import subprocess
import sys
root=Path(sys.argv[1])
cache=Path.home()/".cache/tinygpu/phase4"/root.name
cache.mkdir(exist_ok=True)
for p in sorted((root/"profile").iterdir()):
    db=cache/(p.name+".sqlite")
    if not db.exists():
        subprocess.run(["nsys","export","--type=sqlite","-o",str(db),str(p/"trace.nsys-rep")],check=True)
    con=sqlite3.connect(db)
    ranges=list(con.execute("""select start,end,text from NVTX_EVENTS where end>start and
          (text like 'story-%' or text like 'science-%') order by start"""))
    assert len(ranges)==4,ranges
    tables={r[0] for r in con.execute("select name from sqlite_master where type='table'")}
    records=[]
    for start,end,case in ranges:
        def record(kind,name,count,nbytes,ns):
            records.append((case,kind,name,count,nbytes,ns/1e6))
        for sym,n,ns in con.execute("""select s.value,count(*),sum(k.end-k.start) from CUPTI_ACTIVITY_KIND_KERNEL k
                join StringIds s on s.id=k.shortName where k.start>=? and k.end<=? group by s.value""",(start,end)):
            record("kernel",sym,n,0,ns)
        for kind,size,n,ns in con.execute("""select copyKind,bytes,count(*),sum(end-start) from CUPTI_ACTIVITY_KIND_MEMCPY
                where start>=? and end<=? group by copyKind,bytes""",(start,end)):
            record("copy",{1:"H2D",2:"D2H",8:"D2D"}.get(kind,str(kind)),n,size*n,ns)
        for table in ("CUPTI_ACTIVITY_KIND_RUNTIME","CUPTI_ACTIVITY_KIND_DRIVER"):
            if table not in tables: continue
            for api,n,ns in con.execute(f"""select s.value,count(*),sum(k.end-k.start) from {table} k join StringIds s on s.id=k.nameId
                 where k.start>=? and k.end<=? and (lower(s.value) like '%synchronize%' or lower(s.value) like '%wait%')
                 group by s.value""",(start,end)):
                record("sync_api",api,n,0,ns)
    with (p/"activity.csv").open("w") as f:
        w=csv.writer(f); w.writerow(("case","kind","name","count","bytes_total","ms_total"));w.writerows(records)
    for _,_,case in ranges:
        rs=[r for r in records if r[0]==case]
        print(p.name,case,"kernel_ms",round(sum(r[-1] for r in rs if r[1]=="kernel"),3),
              "argmax",[(r[3],round(r[5],4)) for r in rs if "argmax" in r[2].lower()],
              "copies",[(r[2],r[3],r[4]//r[3],round(r[5],3)) for r in rs if r[1]=="copy" and r[2]=="D2H"],
              "sync",[(r[2],r[3],round(r[5],2)) for r in rs if r[1]=="sync_api"])

