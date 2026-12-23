# -*- coding: utf-8 -*-
"""Scalability of the obligation derivation on synthetic multi-scale triage rules.

Rule shape (same as the study): S scales of n items (answers 0..3), five categories per scale,
one critical item per scale; gate G = every category is the lowest; flag F = some category is
at least 3 or some critical item is answered 3; invariant P7: G implies not F.
The derivation (Z3 proofs, MC/DC and refutation witnesses) is the published tool, unchanged.
Its exact counter enumerates the product of the scale states, which is exponential in S, so the
region is counted here by a dynamic program that carries only the truth of each decision.
Usage: python scalability.py S n  -> one JSON line
"""
import json, os, sys, time
from collections import Counter
import z3
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'preregistration', 'replication_v1'))
import triage_obligations as T


def spec(S, n):
    m = 3 * n
    cp = [round(m * f) for f in (0.2, 0.4, 0.6, 0.8)]
    sc = {'S%d' % s: {'items': list(range(s * n + 1, s * n + n + 1)), 'multiplier': 1, 'cutpoints': cp} for s in range(S)}
    return {'name': 'synthetic %dx%d' % (S, n), 'items': S * n, 'range': [0, 3], 'scales': sc,
            'decisions': {'G': {'op': 'and', 'conds': [{'cat': s, 'eq': 0} for s in sc]},
                          'F': {'op': 'or', 'conds': [{'cat': s, 'ge': 3} for s in sc] + [{'item': v['items'][-1], 'ge': 3} for v in sc.values()]}},
            'invariants': [{'id': 'P7', 'name': 'G implies not F', 'if': 'G', 'then': '!F'}]}


def count_fast(sp, lits):
    """Exact count of the vectors satisfying all literals; linear in the number of scales."""
    names = [l.lstrip('!') for l in lits]
    owner = {i: s for s, sc in sp.scales.items() for i in sc['items']}
    tracked = {a['item'] for d in sp.dec.values() for a in d['conds'] if 'item' in a}
    init = tuple(sp.dec[n]['op'] == 'and' for n in names)
    state = Counter({init: 1})
    for s, sc in sp.scales.items():
        d = Counter({(0, ()): 1})
        for i in sc['items']:
            nd = Counter()
            for (r, tv), c in d.items():
                for v in range(sp.lo, sp.hi + 1):
                    nd[(r + v, tv + ((i, v),) if i in tracked else tv)] += c
            d = nd
        prof = Counter()
        for (r, tv), c in d.items():
            it = dict(tv); p = []
            for n in names:
                vals = [sp.atom_py(a, {s: r}, it) for a in sp.dec[n]['conds'] if a.get('cat') == s or a.get('score') == s or ('item' in a and owner[a['item']] == s)]
                p.append(all(vals) if sp.dec[n]['op'] == 'and' else any(vals))
            prof[tuple(p)] += c
        ns = Counter()
        for st, c in state.items():
            for p, k in prof.items():
                ns[tuple((a and b) if sp.dec[n]['op'] == 'and' else (a or b) for a, b, n in zip(st, p, names))] += c * k
        state = ns
    free = sp.n - len(owner)
    return sum(c for st, c in state.items() if all((not b) if l.startswith('!') else b for b, l in zip(st, lits))) * (sp.hi - sp.lo + 1) ** free


def main(S, n):
    d = spec(S, n); sp = T.Spec(d)
    t0 = time.time()
    # the published run() without its exponential counter
    old = T.count_dp; T.count_dp = lambda sp_, l: count_fast(sp_, l)
    t_c = [0.0]
    def timed(sp_, l):
        a = time.time(); r = count_fast(sp_, l); t_c[0] += time.time() - a; return r
    T.count_dp = timed
    r = T.run(d); T.count_dp = old
    tot = time.time() - t0
    ref = [o for o in r['obligations'] if o['kind'] == 'refutation']
    reg = r['violating_regions'][0]
    return dict(scales=S, items_per_scale=n, items=S * n, conditions=3 * S, proved=sum(p['result'] == 'proved' for p in r['properties']),
                properties=len(r['properties']), coverage=len(r['obligations']) - len(ref), refutation=len(ref), refutation_sat=sum(o['satisfiable'] for o in ref),
                witnesses=len(r['distinct_witnesses']), max_query_ms=max([o['ms'] for o in r['obligations']] + [p['ms'] for p in r['properties']]),
                count_s=round(t_c[0], 3), total_s=round(tot, 2), share=reg['share_of_premise'], p_uniform=reg['p_uniform_random_vector'], z3=r['z3_version'])


if __name__ == '__main__':
    print(json.dumps(main(int(sys.argv[1]), int(sys.argv[2]))), flush=True)
