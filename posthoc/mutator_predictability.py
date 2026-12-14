"""How well does the StrykerJS mutator type predict the second rater's family label? (post hoc, Section 9.5)"""
import sys, json, collections, openpyxl
xlsx, labels, out = sys.argv[1:4]
ws = openpyxl.load_workbook(xlsx, read_only=True)['Family_Rating']
rows = [r for r in list(ws.iter_rows(values_only=True))[1:] if r[0] is not None]
mut = [r[2] for r in rows]; fam = [str(r[5]).strip().lower() for r in rows]
first = json.load(open(labels))
by = collections.defaultdict(collections.Counter)
for m, f in zip(mut, fam): by[m][f] += 1
maj = sum(by[m].most_common(1)[0][1] for m in by)
loo = 0
for m, f in zip(mut, fam):
    c = by[m].copy(); c[f] -= 1
    if sum(c.values()) and c.most_common(1)[0][0] == f: loo += 1
res = dict(n=len(rows), majority_by_mutator=maj, majority_share=maj / len(rows), loo=loo, loo_share=loo / len(rows),
           table={m: dict(by[m]) for m in by})
json.dump(res, open(out, 'w'), indent=1); print(res['n'], maj, round(maj/len(rows),3), loo, round(loo/len(rows),3))
