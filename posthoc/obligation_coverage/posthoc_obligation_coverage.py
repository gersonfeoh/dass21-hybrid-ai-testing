# -*- coding: utf-8 -*-
"""Per-obligation coverage of the archived final suites (Table 3 of the revised manuscript).

Usage:  python posthoc_obligation_coverage.py <repo_dir> <out_dir>
  <repo_dir>  root of dass21-hybrid-ai-testing v1.1.0 (contains ga.py, runs/, posthoc/runs_local_search/,
              data/z3_results.json)
  <out_dir>   folder for per_obligation_coverage.csv and obligation_class_summary.csv

The obligation features are those of the archived code (ga.Features, columns Mt+33 .. Mt+44, in the order
of data/z3_results.json["obligations"]). No generator is re-run; only the logged final suites are read.
Requires the packages of requirements.txt (numpy, pandas, pymoo 0.6.2).
"""
import sys, os, glob, json, collections
import numpy as np
import pandas as pd

repo, out = sys.argv[1], sys.argv[2]
sys.path.insert(0, repo)
from ga import Features, load_pools  # noqa: E402

_, train = load_pools()
F = Features(train)
Mt = F.Mt
names = [o['obligation'] for o in json.load(open(os.path.join(repo, 'data', 'z3_results.json')))['obligations']]
assert len(names) == 12

files = sorted(glob.glob(os.path.join(repo, 'runs', '*.json'))) + \
        sorted(glob.glob(os.path.join(repo, 'posthoc', 'runs_local_search', '*.json')))
per = collections.defaultdict(lambda: np.zeros(12, int))
n = collections.Counter()
rows = []
for f in files:
    r = json.load(open(f))
    S = np.array(r['suite'], np.int8).reshape(-1, 21)
    cov = F.rows[F.rows_for(S)][:, Mt + 33:].any(0)
    per[r['config']] += cov
    n[r['config']] += 1
    rows.append(dict(config=r['config'], seed=r['seed'], mcdc9=int(cov[:9].sum()), refut3=int(cov[9:].sum())))

os.makedirs(out, exist_ok=True)
tab = pd.DataFrame([dict(config=k, n_seeds=n[k], **{'O%d' % (i + 1): int(v) for i, v in enumerate(per[k])})
                    for k in per])
tab.to_csv(os.path.join(out, 'per_obligation_coverage.csv'), index=False)
rl = pd.DataFrame(rows)
summ = rl.groupby('config').agg(runs=('seed', 'size'),
                                all9_mcdc=('mcdc9', lambda s: int((s == 9).sum())),
                                refutation_cases=('refut3', 'sum'),
                                all3_refutation=('refut3', lambda s: int((s == 3).sum())))
summ.to_csv(os.path.join(out, 'obligation_class_summary.csv'))
print(tab.to_string(index=False))
print(summ.to_string())
for i, nm in enumerate(names):
    print('O%d' % (i + 1), nm)
