# -*- coding: utf-8 -*-
"""Exact one-sided permutation test for H1 (added after the pre-registered analysis).

Reads the seven (violating share, refutation coverage) pairs that the frozen analysis script wrote to
hypotheses.json and enumerates all 7! orders of the second variable.
Usage: python h1_exact_permutation.py path/to/hypotheses.json
"""
import itertools, json, sys


def ranks(v):
    s = sorted(v)
    return [s.index(x) + (s.count(x) + 1) / 2 for x in v]


h = json.load(open(sys.argv[1], encoding='utf-8'))['H1']
a, b = ranks(h['shares']), ranks(h['coverage_rates'])
stat = lambda q: sum(x * y for x, y in zip(a, q))
obs = stat(b)
perms = list(itertools.permutations(b))
ge = sum(stat(q) >= obs - 1e-9 for q in perms)
print(json.dumps(dict(n=len(a), rho=h['rho'], at_least_as_large=ge, permutations=len(perms), p_one_sided=ge / len(perms))))
