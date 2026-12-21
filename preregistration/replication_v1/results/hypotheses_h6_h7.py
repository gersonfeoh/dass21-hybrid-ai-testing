# Decision rules for H6 and H7 of PROTOCOL_replication_v1.md (written 21 Dec 2026 after the public timestamp;
# analysis.py held only a placeholder for H6 and no H7 check). Usage: python hypotheses_h6_h7.py <out_dir>
import json, glob, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness as H
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
res = {}
# H6: archived ga.py, B2, budget 1e5, dass21; refutation obligations evaluated with the frozen obligation definitions
spec = json.load(open('specs/dass21.json'))
rows = []
for f in sorted(glob.glob('exp/dass21_budget/B2_*.json')):
    r = json.load(open(f)); X = np.array(r['suite']).reshape(-1, 21)
    ob, ncov = H.obligations_np(spec, X)
    cov = ob.any(0)
    rows.append(dict(seed=r['seed'], n_eval=r['n_eval'], seconds=r['seconds'], all_coverage=bool(cov[:ncov].all()),
                     refutation=[int(x) for x in cov[ncov:]], all_refutation=bool(cov[ncov:].all())))
n_all = sum(r['all_refutation'] for r in rows)
res['H6'] = dict(n_runs=len(rows), budget=rows[0]['n_eval'] if rows else None, seeds_all_three_refutation=n_all,
                 per_obligation=[int(sum(r['refutation'][k] for r in rows)) for k in range(3)],
                 seeds_all_coverage=sum(r['all_coverage'] for r in rows),
                 refutation_cases=int(sum(sum(r['refutation']) for r in rows)),
                 median_seconds=float(np.median([r['seconds'] for r in rows])), supported=bool(n_all < 15))
json.dump(rows, open(os.path.join(OUT, 'h6_runs.json'), 'w'), indent=1)
# H7: every combination in the P7-violating region of epds (total < 10 and item 10 >= 1; total includes item 10)
c = json.load(open('exp/cliot/cliot_mutants.json'))
viol = [(k, o) for k, o in zip(c['combos'], c['original_outputs']) if (k[0] + k[1]) < 10 and k[1] >= 1]
both = [('IMMEDIATE ATTENTION REQUIRED' in o[2] and 'Continue routine postnatal care.' in o[2]) for k, o in viol]
ob = json.load(open('exp/epds/obligations.json'))
wit = [o['witness'] for o in ob['obligations'] if o['kind'] == 'refutation' and o['satisfiable']]
res['H7'] = dict(violating_combinations=len(viol), contradictory=int(sum(both)), witnesses=wit,
                 example=viol[0][1] if viol else None, holds=bool(all(both) and len(viol) > 0),
                 note='outcome known before the public timestamp (ADDENDUM_2026-12-21.md); not confirmatory')
json.dump(res, open(os.path.join(OUT, 'hypotheses_h6_h7.json'), 'w'), indent=1)
print(json.dumps(res, indent=1))
