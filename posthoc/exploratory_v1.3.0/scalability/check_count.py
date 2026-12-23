"""Checks that the linear counter of scalability.py equals the frozen count_dp on the seven study specifications."""
import glob, json, os, sys
from scalability import T, count_fast

here = os.path.dirname(os.path.abspath(__file__)); bad = 0
files = sorted(glob.glob(os.path.join(here, '..', '..', '..', 'preregistration', 'replication_v1', 'specs', '*.json')))
for f in files:
    sp = T.Spec(json.load(open(f, encoding='utf-8'))); g = sp.inv[0]['if']
    a = [T.count_dp(sp, [g]), T.count_dp(sp, [g, 'F'])]; b = [count_fast(sp, [g]), count_fast(sp, [g, 'F'])]
    bad += a != b; print(os.path.basename(f), a, 'equal' if a == b else 'DIFFERENT: %s' % b)
sys.exit(1 if bad or len(files) != 7 else 0)
