# -*- coding: utf-8 -*-
"""triage-obligations: SMT-derived test obligations for questionnaire scoring and triage rules.

Input: a JSON specification of a questionnaire-based screening engine
  - items: number of items, answer range [lo, hi]
  - scales: per scale the item numbers, a score multiplier, and ascending cut-points
            (category k = number of cut-points <= score)
  - decisions: named Boolean decisions, each an AND or OR of atomic conditions
            atomic: {"cat": scale, "<op>": k} | {"item": i, "<op>": v} | {"score": scale, "<op>": v}
            with <op> in eq, ne, ge, le, gt, lt
  - invariants: {"id", "name", "if": lit, "then": lit}, lit = decision name or "!name"

Output (JSON and console):
  1. built-in properties per scale (score range/lattice, complete and disjoint categories, monotonicity)
     and every user invariant, each proved or refuted with a counterexample (Z3)
  2. coverage obligations: unique-cause MC/DC vectors of every decision
  3. refutation obligations: for each refuted invariant, one class per condition of the violated
     decision ("if holds and exactly this condition of the violated decision is true"), with witness
  4. exact count, by dynamic programming over scales, of the response patterns that satisfy the
     invariant premise and of those that violate it, and the probability of the violating region
     under uniform random answers
No sampling is used anywhere; all counts are exact.

Usage: python triage_obligations.py spec.json [out.json]
"""
import json, sys, time, itertools
from collections import Counter, defaultdict
from fractions import Fraction
import z3

OPS = {'eq': lambda a, b: a == b, 'ne': lambda a, b: a != b, 'ge': lambda a, b: a >= b,
       'le': lambda a, b: a <= b, 'gt': lambda a, b: a > b, 'lt': lambda a, b: a < b}


class Spec:
    def __init__(self, d):
        self.d = d
        self.n = d['items']
        self.lo, self.hi = d['range']
        self.scales = d['scales']
        self.dec = d['decisions']
        self.inv = d.get('invariants', [])
        allit = [i for s in self.scales.values() for i in s['items']]
        assert len(allit) == len(set(allit)), 'scales must not share items'

    # ---------- Z3 encoding ----------
    def vars(self, tag=''):
        x = [z3.Int('x%s%d' % (tag, i + 1)) for i in range(self.n)]
        return x, [z3.And(v >= self.lo, v <= self.hi) for v in x]

    def score(self, x, s):
        sc = self.scales[s]
        return sc.get('multiplier', 1) * z3.Sum([x[i - 1] for i in sc['items']])

    def cat_of(self, sv, s):
        return z3.Sum([z3.If(sv >= c, 1, 0) for c in self.scales[s]['cutpoints']])

    def atom(self, x, a):
        op = next(k for k in a if k in OPS)
        if 'cat' in a:
            lhs = self.cat_of(self.score(x, a['cat']), a['cat'])
        elif 'score' in a:
            lhs = self.score(x, a['score'])
        else:
            lhs = x[a['item'] - 1]
        return OPS[op](lhs, a[op])

    def conds(self, x, name):
        return [self.atom(x, a) for a in self.dec[name]['conds']]

    def decision(self, x, name):
        c = self.conds(x, name)
        return z3.And(c) if self.dec[name]['op'] == 'and' else z3.Or(c)

    def lit(self, x, l):
        return z3.Not(self.decision(x, l[1:])) if l.startswith('!') else self.decision(x, l)

    # ---------- plain-Python evaluation (for DP counting) ----------
    def atom_py(self, a, raw, items):
        op = next(k for k in a if k in OPS)
        if 'cat' in a:
            s = a['cat']; v = sum(1 for c in self.scales[s]['cutpoints'] if raw[s] * self.scales[s].get('multiplier', 1) >= c)
        elif 'score' in a:
            v = raw[a['score']] * self.scales[a['score']].get('multiplier', 1)
        else:
            v = items[a['item']]
        return OPS[op](v, a[op])

    def lit_py(self, l, raw, items):
        neg = l.startswith('!'); name = l.lstrip('!')
        vals = [self.atom_py(a, raw, items) for a in self.dec[name]['conds']]
        r = all(vals) if self.dec[name]['op'] == 'and' else any(vals)
        return (not r) if neg else r


def prove(claim, assumptions, xvars):
    s = z3.Solver(); s.add(assumptions); s.add(z3.Not(claim))
    t0 = time.time(); r = s.check(); dt = time.time() - t0
    if r == z3.unsat:
        return dict(result='proved', counterexample=None, ms=round(1000 * dt, 2))
    m = s.model()
    return dict(result='refuted', ms=round(1000 * dt, 2),
                counterexample=[[m.eval(v, model_completion=True).as_long() for v in xv] for xv in xvars])


def witness(sp, x, dom, cond):
    s = z3.Solver(); s.add(dom); s.add(cond)
    t0 = time.time(); r = s.check(); dt = time.time() - t0
    w = [s.model().eval(v, model_completion=True).as_long() for v in x] if r == z3.sat else None
    return dict(satisfiable=r == z3.sat, witness=w, ms=round(1000 * dt, 2))


def mcdc(sp, x, name):
    """Unique-cause MC/DC vectors: AND -> all true and each single false; OR -> all false and each single true."""
    c = sp.conds(x, name); labels = [json.dumps(a, sort_keys=True) for a in sp.dec[name]['conds']]
    base = sp.dec[name]['op'] == 'and'
    out = [('%s: all conditions %s' % (name, 'true' if base else 'false'),
            z3.And([ci if base else z3.Not(ci) for ci in c]))]
    for k in range(len(c)):
        parts = [(z3.Not(ci) if base else ci) if j == k else (ci if base else z3.Not(ci)) for j, ci in enumerate(c)]
        out.append(('%s: only %s %s' % (name, labels[k], 'false' if base else 'true'), z3.And(parts)))
    return out


def count_dp(sp, formula_lits):
    """Exact count of answer vectors satisfying a conjunction of literals, by DP over scales.
    Item-level atoms are tracked per item value for the items they mention."""
    tracked = sorted({a['item'] for d in sp.dec.values() for a in d['conds'] if 'item' in a})
    k = sp.hi - sp.lo + 1
    per = {}
    for s, sc in sp.scales.items():
        d = Counter({(0, ()): 1})
        for i in sc['items']:
            nd = Counter()
            for (r, tv), n in d.items():
                for v in range(sp.lo, sp.hi + 1):
                    ntv = tv + ((i, v),) if i in tracked else tv
                    nd[(r + v, ntv)] += n
            d = nd
        per[s] = d
    free = sp.n - sum(len(sc['items']) for sc in sp.scales.values())
    free_tracked = [i for i in tracked if not any(i in sc['items'] for sc in sp.scales.values())]
    assert not free_tracked, 'tracked items must belong to a scale'
    total = 0
    names = list(per)
    for combo in itertools.product(*[list(per[s].items()) for s in names]):
        raw = {s: combo[j][0][0] for j, s in enumerate(names)}
        items = dict(kv for j in range(len(names)) for kv in combo[j][0][1])
        if all(sp.lit_py(l, raw, items) for l in formula_lits):
            n = 1
            for j in range(len(names)):
                n *= combo[j][1]
            total += n
    return total * (k ** free)


def run(spec_dict):
    sp = Spec(spec_dict)
    x, dom = sp.vars()
    props = []
    for s, sc in sp.scales.items():
        m = sc.get('multiplier', 1); nmax = len(sc['items']) * sp.hi * m
        sv = sp.score(x, s)
        props.append(dict(id='L_%s' % s, name='score of %s in [%d, %d] and a multiple of %d' % (s, len(sc['items']) * sp.lo * m, nmax, m),
                          **prove(z3.And(sv >= len(sc['items']) * sp.lo * m, sv <= nmax, sv % m == 0), dom, [x])))
        t = z3.Int('t_%s' % s); cp = sc['cutpoints']
        props.append(dict(id='C_%s' % s, name='categories of %s complete and disjoint (%d categories)' % (s, len(cp) + 1),
                          **prove(z3.And(sp.cat_of(t, s) >= 0, sp.cat_of(t, s) <= len(cp),
                                         z3.And([z3.Implies(z3.And(t >= cp[j], t < (cp[j + 1] if j + 1 < len(cp) else nmax + 1)), sp.cat_of(t, s) == j + 1) for j in range(len(cp))]),
                                         z3.Implies(t < cp[0], sp.cat_of(t, s) == 0)), [t >= 0, t <= nmax], [[t]])))
        y, domy = sp.vars('y')
        props.append(dict(id='M_%s' % s, name='category of %s monotone in item-wise order' % s,
                          **prove(sp.cat_of(sp.score(x, s), s) <= sp.cat_of(sp.score(y, s), s),
                                  dom + domy + [x[i] <= y[i] for i in range(sp.n)], [x, y])))
    for iv in sp.inv:
        props.append(dict(id=iv['id'], name=iv['name'], **prove(z3.Implies(sp.lit(x, iv['if']), sp.lit(x, iv['then'])), dom, [x])))

    cov = []
    for name in sp.dec:
        for lab, cond in mcdc(sp, x, name):
            cov.append(dict(obligation=lab, kind='coverage', **witness(sp, x, dom, cond)))

    ref, regions = [], []
    for iv in sp.inv:
        if next(p for p in props if p['id'] == iv['id'])['result'] != 'refuted':
            continue
        prem = sp.lit(x, iv['if'])
        then = iv['then']; violated = then.lstrip('!'); neg = then.startswith('!')
        # violating the invariant means the literal 'then' is false: if 'then' = !D, D holds; if 'then' = D, D fails
        c = sp.conds(x, violated); op = sp.dec[violated]['op']
        labels = [json.dumps(a, sort_keys=True) for a in sp.dec[violated]['conds']]
        need_true = neg  # True: D must hold to violate; False: D must fail
        single = (need_true and op == 'and') or (not need_true and op == 'or')
        if single:
            classes = [('all conditions %s' % ('true' if need_true else 'false'),
                        [ci if need_true else z3.Not(ci) for ci in c])]
        else:
            classes = [('only %s %s' % (labels[k], 'true' if need_true else 'false'),
                        [(c[j] if need_true else z3.Not(c[j])) if j == k else (z3.Not(c[j]) if need_true else c[j])
                         for j in range(len(c))]) for k in range(len(c))]
        for lab, parts in classes:
            ref.append(dict(obligation='%s counterexample class: %s and %s %s' % (iv['id'], iv['if'], violated, lab),
                            kind='refutation', invariant=iv['id'], **witness(sp, x, dom, z3.And(prem, *parts))))
        n_prem = count_dp(sp, [iv['if']])
        n_bad = count_dp(sp, [iv['if'], ('!' + then) if not neg else violated])
        k = sp.hi - sp.lo + 1
        regions.append(dict(invariant=iv['id'], premise_patterns=n_prem, violating_patterns=n_bad,
                            share_of_premise=n_bad / n_prem if n_prem else None,
                            p_uniform_random_vector=float(Fraction(n_bad, k ** sp.n)),
                            p_uniform_premise=float(Fraction(n_prem, k ** sp.n))))
    obls = cov + ref
    wit = sorted({tuple(o['witness']) for o in obls if o['satisfiable']})
    return dict(name=spec_dict.get('name'), z3_version=z3.get_version_string(), properties=props,
                obligations=obls, distinct_witnesses=[list(w) for w in wit], violating_regions=regions)


def main():
    spec = json.load(open(sys.argv[1]))
    res = run(spec)
    if len(sys.argv) > 2:
        json.dump(res, open(sys.argv[2], 'w'), indent=1)
    print('==', res['name'])
    for p in res['properties']:
        print('%-8s %-60s %-8s %s' % (p['id'], p['name'][:60], p['result'], p['counterexample'][0] if p['counterexample'] else ''))
    for o in res['obligations']:
        print('%-11s sat=%-5s %s' % (o['kind'], o['satisfiable'], o['obligation']))
    print('distinct witnesses:', len(res['distinct_witnesses']))
    for r in res['violating_regions']:
        print('region %s: %d of %d premise patterns violate (%.4f); P(uniform vector in region) = %.3g' %
              (r['invariant'], r['violating_patterns'], r['premise_patterns'], r['share_of_premise'], r['p_uniform_random_vector']))


if __name__ == '__main__':
    main()
