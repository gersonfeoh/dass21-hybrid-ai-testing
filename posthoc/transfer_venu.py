import sys, os, json, subprocess, numpy as np
REPO, XLSX, OUT = sys.argv[1:4]
sys.path.insert(0, REPO); sys.path.insert(0, os.path.join(REPO, 'article1'))
os.chdir(REPO)
import diagnose as dg
from s1 import Pool, ref_out, SUB
from sklearn.model_selection import StratifiedGroupKFold, GridSearchCV
from sklearn.dummy import DummyClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import f1_score, confusion_matrix
from sklearn.utils.class_weight import compute_sample_weight
from openpyxl import load_workbook
D = dg.D
m = json.load(open(D + 'mutants_S1.json'))
muts = [x for x in m['first_order'] + m['second_order'] if not x['equivalent']]
P, n_b0 = dg.probe_suite()
import uji
ex_meta = [(SUB.index(s), v) for s in SUB for v in uji.KISI]
ex_vecs = uji.bangun(uji.satu_faktor(uji.suite_tuntas()), 'putar')
keep, seen = [], set(map(tuple, np.load(D + 'B0.npy').astype(int).tolist()))
for x, meta in zip(ex_vecs, ex_meta):
    if tuple(x) not in seen:
        seen.add(tuple(x)); keep.append(meta)
ex_meta = keep
R = ref_out(P); O = Pool([x['params'] for x in muts]).run(P); X = dg.features(O, R)
y = np.array([x['family'] for x in muts]); groups = np.array([x['site'].split('|')[0] for x in muts])
labels = sorted(set(y)); le = LabelEncoder().fit(labels); yi = le.transform(y)
s2 = json.load(open(D + 's2_labels.json')); lab = {str(r['id']): r for r in s2}
P.tofile('/tmp/probe.bin')
subprocess.run(['node', os.path.join(REPO, 's2', 'eval_mutants.js'), os.path.join(REPO, 's2', 'reports', 'mutation.json'), '/tmp/probe.bin', '/tmp/probe_s2.out'], check=True, capture_output=True)
O2 = np.fromfile('/tmp/probe_s2.out', np.int8).reshape(-1, len(P), 5)
assert (O2[0] == R).all()
ids = json.load(open('/tmp/probe_s2.out.ids.json'))
wb = load_workbook(XLSX, data_only=True)
venu = {str(int(r[0])): str(r[5]).strip().lower() for r in wb['Family_Rating'].iter_rows(min_row=2, values_only=True) if r[0] is not None}
sel = [k for k, mm in enumerate(ids) if lab[str(mm['id'])]['family'] in labels and not lab[str(mm['id'])]['equivalent']]
X2 = dg.features(O2[1:][sel], R)
y1 = np.array([lab[str(ids[k]['id'])]['family'] for k in sel])
y2 = np.array([venu[str(ids[k]['id'])] for k in sel])
preds = {'Rules': np.array(dg.rules(O2[1:][sel], R, n_b0, ex_meta)).astype(str)}
for name, (est, grid) in dg.models(2026).items():
    inner = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=0)
    gs = GridSearchCV(est, grid, cv=list(inner.split(X, yi, groups)), scoring='f1_macro', n_jobs=-1)
    if name == 'XGBoost': gs.fit(X, yi, sample_weight=compute_sample_weight('balanced', yi))
    else: gs.fit(X, yi)
    preds[name] = le.inverse_transform(gs.predict(X2)).astype(str)
res = {'n': len(sel)}
# (a) first-rater labels (reproduction of published S1->S2)
# (b) second-rater labels, restricted to mutants the second rater put into one of the five families
mask = np.isin(y2, labels)
res['n_second_in_five_families'] = int(mask.sum())
res['second_label_counts'] = {c: int((y2 == c).sum()) for c in sorted(set(y2))}
for nm, p in preds.items():
    l1 = sorted(set(y1)); l2 = sorted(set(y2[mask]))
    res[nm] = dict(first=dict(acc=float((p == y1).mean()), macro_f1=float(f1_score(y1, p, labels=l1, average='macro', zero_division=0))),
                   second_all=dict(acc=float((p == y2).mean())),
                   second_5fam=dict(n=int(mask.sum()), acc=float((p[mask] == y2[mask]).mean()), macro_f1=float(f1_score(y2[mask], p[mask], labels=l2, average='macro', zero_division=0))))
json.dump(res, open(OUT, 'w'), indent=1); print(json.dumps(res, indent=1))
