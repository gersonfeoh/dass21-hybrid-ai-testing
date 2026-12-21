# -*- coding: utf-8 -*-
"""Analysis of the replication runs with the decision rules of PROTOCOL_replication_v1.md.
Usage: python analysis.py <tool_dir> <out_dir>
Reads exp/<subject>/runs/*.json and exp/<subject>/obligations.json; adds seeded baselines (B1+W, B2+W, B2+Wa);
writes summary CSVs and hypotheses.json."""
import json, os, sys, glob, collections
import numpy as np, pandas as pd
from scipy import stats
T, OUT = sys.argv[1], sys.argv[2]
sys.path.insert(0, T)
import harness as H

SUBJ = ['dass21', 'phq9', 'phq9_max', 'epds', 'epds_max', 'phq9gad7', 'phq9gad7_max']
NEW = SUBJ[1:]
UNC = ['B1', 'B2', 'A1p', 'LSR']
os.makedirs(OUT, exist_ok=True)


def a12(x, y):
    x, y = np.asarray(x), np.asarray(y)
    return float(((x[:, None] > y[None]).sum() + 0.5 * (x[:, None] == y[None]).sum()) / (len(x) * len(y)))


rows = []; share = {}
cliot = json.load(open(os.path.join(T, 'exp/cliot/cliot_mutants.json'))) if os.path.exists(os.path.join(T, 'exp/cliot/cliot_mutants.json')) else None
for s in SUBJ:
    d = os.path.join(T, 'exp', s)
    if not os.path.isdir(os.path.join(d, 'runs')):
        continue
    spec = json.load(open(os.path.join(T, 'specs', s + '.json')))
    ob = json.load(open(os.path.join(d, 'obligations.json')))
    share[s] = ob['violating_regions'][0]['share_of_premise']
    F = H.Features(spec, d)
    W = [list(w) for w in ob['distinct_witnesses']]
    for f in sorted(glob.glob(os.path.join(d, 'runs', '*.json'))):
        r = json.load(open(f))
        suites = {r['config']: r['suite']}
        if r['config'] in ('B1', 'B2'):
            S = [list(v) for v in np.array(r['suite']).reshape(-1, spec['items'])]
            Wt = set(map(tuple, W))
            seeded = (W + [v for v in S if tuple(v) not in Wt])[:len(S)]
            suites[r['config'] + '+W'] = seeded
            if r['config'] == 'B2':
                suites['B2+Wa'] = W + S
        for cfg, suite in suites.items():
            e = H.evaluate(spec, F, suite) if cfg != r['config'] else {k: r[k] for k in ('all_coverage', 'all_refutation', 'all_obligations', 'refutation_covered', 'ms_heldout', 'bcov', 'minimised_size', 'obligations', 'kind')}
            row = dict(subject=s, config=cfg, seed=r['seed'], seconds=r['seconds'] if cfg == r['config'] else np.nan, **{k: e[k] for k in ('all_coverage', 'all_refutation', 'all_obligations', 'refutation_covered', 'ms_heldout', 'bcov', 'minimised_size')})
            row['n_refutation'] = int(sum(1 for k in e['kind'] if k == 'refutation'))
            if s == 'epds' and cliot is not None:
                X = np.array(suite).reshape(-1, spec['items'])
                combos = {(int(v[:9].sum()), int(v[9])) for v in X}
                live = [m for m in cliot['mutants'] if not m['equivalent']]
                row['ms_code_cliot'] = float(np.mean([any(tuple(c) in combos for c in m['killing_combos']) for m in live]))
            rows.append(row)
df = pd.DataFrame(rows)
df.to_csv(os.path.join(OUT, 'runs_all.csv'), index=False)

g = df.groupby(['subject', 'config'])
summ = g.agg(n=('seed', 'size'), all_cov=('all_coverage', 'sum'), all_ref=('all_refutation', 'sum'), all_obl=('all_obligations', 'sum'),
             ref_cases=('refutation_covered', 'sum'), n_ref=('n_refutation', 'first'), ms_med=('ms_heldout', 'median'),
             size_med=('minimised_size', 'median'), bcov_med=('bcov', 'median'), sec_med=('seconds', 'median'))
if 'ms_code_cliot' in df:
    summ['ms_code_cliot_med'] = g['ms_code_cliot'].median()
summ.to_csv(os.path.join(OUT, 'summary.csv'))

hyp = {}
# H1
xs, ys = [], []
for s in SUBJ:
    sub = df[(df.subject == s) & df.config.isin(UNC)]
    if len(sub):
        xs.append(share[s]); ys.append(sub.refutation_covered.sum() / (sub.n_refutation.iloc[0] * len(sub)))
if len(xs) >= 3:
    rho, p2 = stats.spearmanr(xs, ys)
    hyp['H1'] = dict(shares=xs, coverage_rates=ys, rho=float(rho), p_one_sided=float(p2 / 2 if rho > 0 else 1 - p2 / 2),
                     supported=bool(rho > 0 and p2 / 2 < 0.05))


def cnt(s, c, col):
    return int(df[(df.subject == s) & (df.config == c)][col].sum())


hyp['H2'] = {s: dict(B2_all_coverage=cnt(s, 'B2', 'all_coverage'), supported=cnt(s, 'B2', 'all_coverage') >= 27) for s in NEW if s in share}
h3 = {}
for s in NEW:
    if s not in share: continue
    a = df[(df.subject == s) & (df.config == 'B2+W')]; b = df[(df.subject == s) & (df.config == 'B2')]
    h3[s] = dict(B2W_all=int(a.all_obligations.sum()), B2W_ms=float(a.ms_heldout.median()), B2_ms=float(b.ms_heldout.median()),
                 supported=bool(a.all_obligations.sum() == 30 and a.ms_heldout.median() >= b.ms_heldout.median() - 0.02))
hyp['H3'] = h3
h4 = {}
for s in NEW:
    if s not in share: continue
    b3 = cnt(s, 'B3', 'all_obligations'); a3 = cnt(s, 'A3p', 'all_obligations')
    p = stats.fisher_exact([[b3, 30 - b3], [a3, 30 - a3]], alternative='greater')[1]
    h4[s] = dict(B3_all=b3, A3p_all=a3, fisher_p=float(p), share=share[s],
                 supported=bool(b3 >= 27 and (share[s] >= 0.10 or p < 0.05)))
hyp['H4'] = h4
h5 = {}
for s in NEW:
    if s not in share: continue
    b2ref = cnt(s, 'B2', 'all_refutation')
    if b2ref <= 15:
        x = df[(df.subject == s) & (df.config == 'B2')].ms_heldout; y = df[(df.subject == s) & (df.config == 'B3')].ms_heldout
        A = a12(y, x); b3 = cnt(s, 'B3', 'all_obligations'); b2 = cnt(s, 'B2', 'all_obligations')
        p = stats.fisher_exact([[b3, 30 - b3], [b2, 30 - b2]], alternative='greater')[1]
        h5[s] = dict(B2_all_refutation=b2ref, A12_B3_vs_B2_ms=A, fisher_p=float(p), supported=bool(abs(A - 0.5) < 0.14 and p < 0.05))
    else:
        h5[s] = dict(B2_all_refutation=b2ref, applicable=False)
hyp['H5'] = h5
bud = glob.glob(os.path.join(T, 'exp', 'dass21_budget', '*.json'))
if bud:
    sys.path.insert(0, '/home/user/zen/dass21-hybrid-ai-testing')
    hyp['H6_files'] = len(bud)
json.dump(hyp, open(os.path.join(OUT, 'hypotheses.json'), 'w'), indent=1, default=float)
print(summ.to_string())
print(json.dumps(hyp, indent=1, default=float))
