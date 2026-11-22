import array
import math
from pathlib import Path
d = Path("phase3/correctness")
def load(label):
    a = array.array("f")
    a.frombytes((d / (label + ".f32")).read_bytes())
    assert len(a) == 8 * 248320 and all(map(math.isfinite, a))
    return a
a, b = load("baseline"), load("rowpair")
errors = [abs(x-y) for x,y in zip(a,b)]
tops = lambda z: [max(range(248320), key=z[i:i+248320].__getitem__) for i in range(0,len(z),248320)]
print("values", len(a), "max_abs", max(errors), "rms", math.sqrt(sum(x*x for x in errors)/len(a)))
print("top_ids",tops(a),tops(b))
assert max(errors) <= 1e-4 and tops(a) == tops(b)
