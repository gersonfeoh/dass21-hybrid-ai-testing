import json, sys, numpy as np
from sklearn.metrics import cohen_kappa_score
from openpyxl import load_workbook
xlsx, labels_json, evaljson, out = sys.argv[1:5]
L = {r['id']: r for r in json.load(open(labels_json))}
wb = load_workbook(xlsx, data_only=True)
def read(ws):
    return {str(int(r[0])): (str(r[5]).strip().lower(), r[6]) for r in ws.iter_rows(min_row=2, values_only=True) if r[0] is not None}
fam2 = read(wb['Family_Rating']); rev2 = read(wb['Survivor_Review'])
ids = sorted(fam2, key=int)
a = np.array([L[i]['family'] for i in ids]); b = np.array([fam2[i][0] for i in ids])
sids = sorted(rev2, key=int)
sa = np.array([L[i]['review'] for i in sids]); sb = np.array([rev2[i][0] for i in sids])
rng = np.random.default_rng(2026)
def boot(x, y, labs, B=5000):
    ks = []
    n = len(x)
    for _ in range(B):
        idx = rng.integers(0, n, n)
        if len(set(x[idx]) | set(y[idx])) < 2: continue
        ks.append(cohen_kappa_score(x[idx], y[idx], labels=labs))
    return [float(np.percentile(ks, 2.5)), float(np.percentile(ks, 97.5))]
F = ['mapping', 'threshold', 'scaling', 'flag', 'gate', 'other']; S = ['equivalent', 'not_observable', 'killable']
res = {}
res['family'] = dict(n=len(a), agree=float((a == b).mean()), kappa=float(cohen_kappa_score(a, b, labels=F)), ci=boot(a, b, F),
                     per_first_label={f: dict(n=int((a == f).sum()), agree=int(((a == f) & (b == f)).sum())) for f in F},
                     second_counts={f: int((b == f).sum()) for f in F})
res['survivor'] = dict(n=len(sa), agree=float((sa == sb).mean()), kappa=float(cohen_kappa_score(sa, sb, labels=S)), ci=boot(sa, sb, S),
                       second_counts={s: int((sb == s).sum()) for s in S}, first_counts={s: int((sa == s).sum()) for s in S})
# binary: removed from denominator (equivalent or not_observable) vs killable
res['survivor_binary_excluded_vs_killable'] = dict(agree=float(((sb != 'killable') == True).mean()))
# MS sensitivity: denominator under second rater's review
E = json.load(open(evaljson))
killable2 = [i for i in sids if rev2[i][0] == 'killable']
den1 = 178 - len(sids); den2 = den1 + len(killable2)
res['ms_sensitivity'] = dict(den_first=den1, den_second=den2, killable_by_second=killable2)
rows = []
for k, runs in E.items():
    if not isinstance(runs, list): continue
    for r in runs:
        if 'full_ms_S2' in r and r.get('full_ms_S2') is not None:
            rows.append((r['config'], r['full_ms_S2'] * den1 / den2))
cfg = {}
for c, v in rows: cfg.setdefault(c, []).append(v)
res['ms_S2_under_second_rater'] = {c: dict(n=len(v), median=float(np.median(v))) for c, v in cfg.items()}
json.dump(res, open(out, 'w'), indent=1)
print(json.dumps(res, indent=1))
