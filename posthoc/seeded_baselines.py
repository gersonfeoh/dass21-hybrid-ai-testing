import sys, os, json, glob, numpy as np
REPO, OUT = sys.argv[1:3]
sys.path.insert(0, REPO); sys.path.insert(0, os.path.join(REPO, 'article1')); os.chdir(REPO)
from evaluate_lib import Evaluator
z = json.load(open('data/z3_results.json'))
W = [o['witness'] for o in z['obligations']]
# add P7 counterexample class witnesses if obligations list has fewer than 12 witnesses
print('obligation witnesses', len(W))
Wu = [list(x) for x in dict.fromkeys(tuple(w) for w in W)]
print('distinct witnesses', len(Wu))
runs = []
runs.append(dict(config='O', seed=0, suite=Wu))
for cfg in ('B1', 'B2'):
    for f in sorted(glob.glob('runs/%s_*.json' % cfg)):
        r = json.load(open(f))
        S = [list(v) for v in np.array(r['suite']).reshape(-1, 21)]
        seeded = Wu + [v for v in S if tuple(v) not in set(map(tuple, Wu))]
        seeded = seeded[:len(S)]          # same budget B = 35: witnesses replace the last vectors
        runs.append(dict(config=cfg + '+O', seed=r['seed'], suite=seeded))
        runs.append(dict(config=cfg + '+O47', seed=r['seed'], suite=Wu + S))   # witnesses appended
ev = Evaluator(tag='seeded_tmp')
res, kills, index = ev.evaluate(runs)
json.dump(res, open(OUT, 'w'), indent=1)
from collections import defaultdict
agg = defaultdict(list)
for r in res: agg[r['config']].append(r)
keys = ['full_ms_S1_eval', 'full_ms_S1_eval_2nd', 'full_ms_S2', 'min_ms_S1_eval', 'min_ms_S2', 'minimised_size', 'bcov', 'mcdc', 'obligations']
for c, rs in agg.items():
    print(c, len(rs), {k: (round(float(np.median([r[k] for r in rs])), 4), round(float(np.subtract(*np.percentile([r[k] for r in rs], [75, 25]))), 4)) for k in keys},
          'all12', sum(r['obligations'] == 12 for r in rs))
