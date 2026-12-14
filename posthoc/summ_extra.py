import json, sys, numpy as np
from scipy.stats import mannwhitneyu
R = json.load(open(sys.argv[1])); out = sys.argv[2]
cfgs = ['B0', 'B1', 'B2', 'B3', "A1'", "A3'", 'B2+W', 'LS-R', 'LS-LZ', 'LS-RZ']
K = ['full_ms_S1_eval', 'full_ms_S2', 'min_ms_S1_eval', 'min_ms_S2', 'minimised_size', 'bcov', 'mcdc', 'obligations',
     'ms@3_S1_eval', 'ms@5_S1_eval', 'ms@10_S1_eval', 'napfd_S1_eval', 'ms@3_S2', 'ms@5_S2', 'ms@10_S2', 'napfd_S2', 'seconds']
g = lambda c, k: np.array([r[k] for r in R if r['config'] == c], float)
desc = {}
for c in cfgs:
    desc[c] = {k: dict(median=float(np.median(g(c, k))), iqr=float(np.subtract(*np.percentile(g(c, k), [75, 25])))) for k in K}
    desc[c]['all12'] = int((g(c, 'obligations') == 12).sum()); desc[c]['n'] = len(g(c, 'obligations'))
def a12(x, y): return float(sum((a > y).sum() + 0.5 * (a == y).sum() for a in x) / (len(x) * len(y)))
def holm(ps):
    o = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0
    for r, i in enumerate(o): run = max(run, min(1, (m - r) * ps[i])); adj[i] = run
    return adj
comps = [('B3', 'LS-LZ'), ('LS-LZ', 'LS-RZ'), ("A3'", 'LS-RZ'), ('B2', 'LS-R'), ('LS-LZ', 'B2+W'), ('B3', 'B2+W'), ('B3', 'B2'), ('B3', 'B1'), ('B2', 'B1')]
mk = ['full_ms_S1_eval', 'full_ms_S2', 'minimised_size', 'bcov', 'obligations', 'ms@5_S1_eval', 'ms@5_S2', 'napfd_S1_eval', 'napfd_S2']
tests = {}
for k in mk:
    ps, rows = [], []
    for a, b in comps:
        x, y = g(a, k), g(b, k)
        p = 1.0 if (np.all(x == x[0]) and np.all(y == x[0])) else float(mannwhitneyu(x, y, alternative='two-sided').pvalue)
        rows.append(dict(a=a, b=b, A12=a12(x, y), p=p)); ps.append(p)
    for r, ph in zip(rows, holm(np.array(ps))): r['p_holm'] = float(ph)
    tests[k] = rows
# B0 vs distributions (deterministic): share of seeds better/equal/worse
vsb0 = {k: {c: dict(better=int((g(c, k) > g('B0', k)[0]).sum()), equal=int((g(c, k) == g('B0', k)[0]).sum()), worse=int((g(c, k) < g('B0', k)[0]).sum())) for c in cfgs[1:]} for k in ['ms@5_S1_eval', 'ms@5_S2', 'napfd_S2']}
json.dump(dict(descriptive=desc, tests=tests, vs_B0=vsb0), open(out, 'w'), indent=1)
for c in cfgs:
    d = desc[c]; print('%-6s' % c, ' '.join('%s=%.3f(%.3f)' % (k.replace('full_ms_', 'ms').replace('_S1_eval', 'S1'), d[k]['median'], d[k]['iqr']) for k in K), 'all12=%d' % d['all12'])
for k, rows in tests.items():
    print(k, '; '.join('%s vs %s A=%.2f p=%.3g' % (r['a'], r['b'], r['A12'], r['p_holm']) for r in rows))
print(json.dumps(vsb0))
