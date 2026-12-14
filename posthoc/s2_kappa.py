# -*- coding: utf-8 -*-
"""Inter-rater agreement for the S2 mutant labels.
Usage: python3 s2_kappa.py <completed S2_Second_Rater_CRediT_Kit.xlsx> <data/s2_labels.json> [out.json]
Compares the second rater (sheets Family_Rating and Survivor_Review) with the first-rater labels in s2_labels.json
and reports raw agreement, Cohen kappa, and the confusion matrix for each label. Empty cells are reported, not imputed."""
import json, sys
from collections import Counter
from openpyxl import load_workbook
from sklearn.metrics import cohen_kappa_score, confusion_matrix


def read(ws, col):
    out = {}
    for r in ws.iter_rows(min_row=2, values_only=True):
        if r[0] is None:
            continue
        v = r[col - 1]
        out[str(int(r[0]))] = str(v).strip().lower() if v not in (None, '') else None
    return out


def agree(first, second, labels):
    ids = sorted(first, key=int)
    missing = [i for i in ids if second.get(i) is None]
    ids = [i for i in ids if second.get(i) is not None]
    a = [first[i] for i in ids]; b = [second[i] for i in ids]
    k = cohen_kappa_score(a, b, labels=labels) if len(set(a) | set(b)) > 1 else None
    return dict(n=len(ids), missing=missing, raw_agreement=sum(x == y for x, y in zip(a, b)) / len(ids) if ids else None,
                cohen_kappa=k, labels=labels, confusion=confusion_matrix(a, b, labels=labels).tolist() if ids else None,
                disagreements=[dict(id=i, first=first[i], second=second[i]) for i in ids if first[i] != second[i]])


def main(xlsx, labels_json, out=None):
    L = json.load(open(labels_json))
    wb = load_workbook(xlsx, data_only=True)
    fam1 = {str(r['id']): r['family'] for r in L}
    rev1 = {str(r['id']): r['review'] for r in L if r['review'] != 'killed'}
    res = dict(family=agree(fam1, read(wb['Family_Rating'], 6), ['mapping', 'threshold', 'scaling', 'flag', 'gate', 'other']),
               survivor_review=agree(rev1, read(wb['Survivor_Review'], 6), ['equivalent', 'not_observable', 'killable']))
    print(json.dumps({k: {x: v[x] for x in ('n', 'raw_agreement', 'cohen_kappa')} | {'missing': len(v['missing']), 'disagreements': len(v['disagreements'])} for k, v in res.items()}, indent=1))
    if out:
        json.dump(res, open(out, 'w'), indent=1)


if __name__ == '__main__':
    main(*sys.argv[1:4])
