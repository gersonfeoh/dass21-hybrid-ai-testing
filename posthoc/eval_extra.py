"""Evaluate LS runs and compute non-saturated metrics for every configuration.
Prioritisation (identical for all configurations): additional greedy on the GA's per-vector
feature rows (training kills, boundary points, MC/DC, obligations), ties by original order.
MS@k: MS of the first k prioritised vectors. NAPFD (normalised APFD for faults not all detected):
p - sum(TF)/(n*m) + p/(2n), TF = position of the first killing vector (0 if not killed), p = killed share."""
import sys, os, json, glob, numpy as np
REPO, LSDIR, SEEDED, OUT = sys.argv[1:5]
sys.path.insert(0, REPO); sys.path.insert(0, os.path.join(REPO, 'article1')); os.chdir(REPO)
from evaluate_lib import Evaluator
runs = []
for c in ('B1', 'B2', 'B3', 'A1p', 'A3p'):
    for f in sorted(glob.glob('runs/%s_*.json' % c)): runs.append(json.load(open(f)))
for f in sorted(glob.glob(os.path.join(LSDIR, '*.json'))): runs.append(json.load(open(f)))
B0 = np.load('data/B0.npy').astype(int).tolist(); runs.append(dict(config='B0', seed=0, suite=B0))
z = json.load(open('data/z3_results.json')); Wu = [list(x) for x in dict.fromkeys(tuple(o['witness']) for o in z['obligations'])]
for f in sorted(glob.glob('runs/B2_*.json')):
    r = json.load(open(f)); S = [list(v) for v in np.array(r['suite']).reshape(-1, 21)]
    seeded = (Wu + [v for v in S if tuple(v) not in set(map(tuple, Wu))])[:len(S)]
    runs.append(dict(config='B2+W', seed=r['seed'], suite=seeded))
ev = Evaluator(tag='extra_tmp')
res, kills, index = ev.evaluate(runs)
F = ev.feats
def prioritise(S):
    rows = F.rows[F.rows_for(S)]
    order, cov, left = [], np.zeros(rows.shape[1], bool), list(range(len(S)))
    while left:
        gain = [(rows[i] & ~cov).sum() for i in left]
        j = left[int(np.argmax(gain))]
        order.append(j); cov |= rows[j]; left.remove(j)
    return order
for r, out in zip(runs, res):
    S = np.unique(np.array(r['suite'], np.int8).reshape(-1, 21), axis=0)
    o = prioritise(S); idx = np.array([index[S[i].tobytes()] for i in o]); n = len(idx)
    for pool in ('S1_eval', 'S2'):
        K = kills[pool][idx]                     # (n, m)
        m = K.shape[1]; det = K.any(0); first = np.where(det, K.argmax(0) + 1, 0); p = det.mean()
        out['napfd_' + pool] = float(p - first.sum() / (n * m) + p / (2 * n))
        for k in (3, 5, 10):
            out['ms@%d_%s' % (k, pool)] = float(K[:k].any(0).mean())
json.dump(res, open(OUT, 'w'), indent=1)
