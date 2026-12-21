# -*- coding: utf-8 -*-
"""Generic re-implementation of the archived DASS-21 test-generation configurations (ga.py, local_search.py,
seeded_baselines.py) for any questionnaire triage specification understood by triage_obligations.py.

Usage:
  python harness.py mutants <spec.json> <outdir>               # build and save the mutant pool (Z3 equivalence)
  python harness.py run <spec.json> <outdir> <config> <seed>   # one generator run (needs the mutant pool)
  python harness.py batch <spec.json> <outdir> <cfg1,cfg2,..> <seed_from> <seed_to> <n_proc>
Configurations: B1, B2, A1p, A3p, B3, LSR, LSLZ (as in the protocol). Seeded baselines are computed in analysis.
"""
import json, sys, os, time, copy, itertools, math
import numpy as np
import z3
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import triage_obligations as TO

B = 35
BUDGET = 20000
POP = 50
OPS = TO.OPS


# ------------------------------------------------------------------ numeric evaluation of a specification
def atom_np(spec, a, X):
    op = next(k for k in a if k in OPS)
    if 'cat' in a or 'score' in a:
        s = a.get('cat', a.get('score'))
        sc = spec['scales'][s]
        score = sc.get('multiplier', 1) * X[:, np.array(sc['items']) - 1].sum(1) if sc['items'] else np.zeros(len(X), int)
        v = (score[:, None] >= np.array(sc['cutpoints'])[None, :]).sum(1) if 'cat' in a else score
    else:
        v = X[:, a['item'] - 1]
    return OPS[op](v, a[op])


def outputs(spec, X):
    X = np.asarray(X, np.int16)
    cols = []
    for s, sc in spec['scales'].items():
        score = sc.get('multiplier', 1) * X[:, np.array(sc['items'], int) - 1].sum(1) if sc['items'] else np.zeros(len(X), int)
        cols.append((score[:, None] >= np.array(sc['cutpoints'])[None, :]).sum(1))
    for name, d in spec['decisions'].items():
        c = np.stack([atom_np(spec, a, X) for a in d['conds']], 1)
        cols.append(c.all(1) if d['op'] == 'and' else c.any(1))
    return np.stack(cols, 1).astype(np.int8)


def obligations_np(spec, X):
    """Same obligations, same order, as triage_obligations.run (coverage then refutation)."""
    X = np.asarray(X, np.int16)
    cols = []
    for name, d in spec['decisions'].items():
        c = np.stack([atom_np(spec, a, X) for a in d['conds']], 1)
        base = d['op'] == 'and'
        cols.append(c.all(1) if base else (~c).all(1))
        for k in range(c.shape[1]):
            m = np.ones(len(X), bool)
            for j in range(c.shape[1]):
                want = (not base) if j == k else base
                m &= c[:, j] if want else ~c[:, j]
            cols.append(m)
    ncov = len(cols)
    for iv in spec.get('invariants', []):
        prem_name = iv['if'].lstrip('!'); pd = spec['decisions'][prem_name]
        pc = np.stack([atom_np(spec, a, X) for a in pd['conds']], 1)
        prem = pc.all(1) if pd['op'] == 'and' else pc.any(1)
        if iv['if'].startswith('!'):
            prem = ~prem
        then = iv['then']; viol = then.lstrip('!'); need_true = then.startswith('!')
        vd = spec['decisions'][viol]; c = np.stack([atom_np(spec, a, X) for a in vd['conds']], 1); op = vd['op']
        single = (need_true and op == 'and') or (not need_true and op == 'or')
        if single:
            cols.append(prem & ((c if need_true else ~c).all(1)))
        else:
            for k in range(c.shape[1]):
                m = prem.copy()
                for j in range(c.shape[1]):
                    if j == k:
                        m &= c[:, j] if need_true else ~c[:, j]
                    else:
                        m &= ~c[:, j] if need_true else c[:, j]
                cols.append(m)
    return np.stack(cols, 1), ncov


def boundary_points(spec):
    bps = []
    for si, (s, sc) in enumerate(spec['scales'].items()):
        m = sc.get('multiplier', 1); n = len(sc['items'])
        ach = np.arange(n * spec['range'][0], n * spec['range'][1] + 1) * m
        for c in sc['cutpoints']:
            lo = ach[ach < c]; hi = ach[ach >= c]
            if len(lo): bps.append((si, int(lo.max())))
            if len(hi): bps.append((si, int(hi.min())))
    return bps


def scores_np(spec, X):
    return np.stack([sc.get('multiplier', 1) * X[:, np.array(sc['items']) - 1].sum(1) for sc in spec['scales'].values()], 1)


# ------------------------------------------------------------------ mutants
def make_mutants(spec):
    muts = []
    lo, hi = spec['range']
    scales = list(spec['scales'])
    for s in scales:
        sc = spec['scales'][s]; m = sc.get('multiplier', 1); nmax = len(sc['items']) * hi * m
        for j, c in enumerate(sc['cutpoints']):
            for d in (-4, -3, -2, -1, 1, 2, 3, 4):
                cp = list(sc['cutpoints']); cp[j] = c + d
                if cp[j] <= 0 or cp[j] > nmax or any(cp[k] >= cp[k + 1] for k in range(len(cp) - 1)):
                    continue
                t = copy.deepcopy(spec); t['scales'][s]['cutpoints'] = cp
                muts.append(dict(family='threshold', site='%s.c%d' % (s, j), desc='%s cut %d %+d' % (s, j, d), spec=t))
        t = copy.deepcopy(spec); t['scales'][s]['multiplier'] = m + 1
        muts.append(dict(family='scaling', site='%s.mult' % s, desc='%s multiplier %d' % (s, m + 1), spec=t))
        for i in sc['items']:
            t = copy.deepcopy(spec); t['scales'][s]['items'] = [x for x in sc['items'] if x != i]
            muts.append(dict(family='mapping', site='item%d' % i, desc='item %d removed from %s' % (i, s), spec=t))
            for s2 in scales:
                if s2 != s:
                    t = copy.deepcopy(spec); t['scales'][s]['items'] = [x for x in sc['items'] if x != i]
                    t['scales'][s2]['items'] = sorted(t['scales'][s2]['items'] + [i])
                    muts.append(dict(family='mapping', site='item%d' % i, desc='item %d moved %s->%s' % (i, s, s2), spec=t))
    for name, d in spec['decisions'].items():
        fam = 'decision_' + name
        for k, a in enumerate(d['conds']):
            op = next(x for x in a if x in OPS)
            for op2 in OPS:
                if op2 == op:
                    continue
                t = copy.deepcopy(spec); aa = t['decisions'][name]['conds'][k]; v = aa.pop(op); aa[op2] = v
                muts.append(dict(family=fam, site='%s.a%d' % (name, k), desc='%s atom %d op %s->%s' % (name, k, op, op2), spec=t))
            for dv in (-1, 1):
                t = copy.deepcopy(spec); t['decisions'][name]['conds'][k][op] += dv
                muts.append(dict(family=fam, site='%s.a%d' % (name, k), desc='%s atom %d const %+d' % (name, k, dv), spec=t))
            if len(d['conds']) >= 2:
                t = copy.deepcopy(spec); del t['decisions'][name]['conds'][k]
                muts.append(dict(family=fam, site='%s.a%d' % (name, k), desc='%s atom %d removed' % (name, k), spec=t))
        t = copy.deepcopy(spec); t['decisions'][name]['op'] = 'or' if d['op'] == 'and' else 'and'
        muts.append(dict(family=fam, site='%s.op' % name, desc='%s and/or swap' % name, spec=t))
    return muts


def z3_outputs(spec, x):
    out = []
    for s, sc in spec['scales'].items():
        score = sc.get('multiplier', 1) * (z3.Sum([x[i - 1] for i in sc['items']]) if sc['items'] else z3.IntVal(0))
        out.append(z3.Sum([z3.If(score >= c, 1, 0) for c in sc['cutpoints']]))
    for name, d in spec['decisions'].items():
        cs = []
        for a in d['conds']:
            op = next(k for k in a if k in OPS)
            if 'cat' in a or 'score' in a:
                s = a.get('cat', a.get('score')); sc = spec['scales'][s]
                score = sc.get('multiplier', 1) * (z3.Sum([x[i - 1] for i in sc['items']]) if sc['items'] else z3.IntVal(0))
                lhs = z3.Sum([z3.If(score >= c, 1, 0) for c in sc['cutpoints']]) if 'cat' in a else score
            else:
                lhs = x[a['item'] - 1]
            cs.append(OPS[op](lhs, a[op]))
        out.append(z3.If(z3.And(cs) if d['op'] == 'and' else z3.Or(cs), 1, 0))
    return out


def equivalent(spec, mspec):
    x = [z3.Int('x%d' % (i + 1)) for i in range(spec['items'])]
    s = z3.Solver(); s.add([z3.And(v >= spec['range'][0], v <= spec['range'][1]) for v in x])
    a, b = z3_outputs(spec, x), z3_outputs(mspec, x)
    s.add(z3.Or([p != q for p, q in zip(a, b)]))
    return s.check() == z3.unsat


def build_pool(spec_path, outdir):
    spec = json.load(open(spec_path))
    muts = make_mutants(spec)
    for m in muts:
        m['equivalent'] = equivalent(spec, m['spec'])
    rng = np.random.default_rng(2026)
    fams = sorted({m['family'] for m in muts})
    for f in fams:
        sites = sorted({m['site'] for m in muts if m['family'] == f})
        rng.shuffle(sites)
        ntr = math.ceil(0.7 * len(sites))
        tr = set(sites[:ntr])
        for m in muts:
            if m['family'] == f:
                m['pool'] = 'train' if m['site'] in tr else 'eval'
    os.makedirs(outdir, exist_ok=True)
    json.dump(muts, open(os.path.join(outdir, 'mutants.json'), 'w'))
    tro = TO.run(spec)
    json.dump(tro, open(os.path.join(outdir, 'obligations.json'), 'w'), indent=1)
    ne = [m for m in muts if not m['equivalent']]
    print('mutants', len(muts), 'equivalent', len(muts) - len(ne), 'train', sum(m['pool'] == 'train' for m in ne),
          'eval', sum(m['pool'] == 'eval' for m in ne))
    return muts


# ------------------------------------------------------------------ features (as ga.Features)
class Features:
    def __init__(self, spec, outdir):
        self.spec = spec
        muts = json.load(open(os.path.join(outdir, 'mutants.json')))
        tro = json.load(open(os.path.join(outdir, 'obligations.json')))
        self.sat = np.array([o['satisfiable'] for o in tro['obligations']])
        self.train = [m['spec'] for m in muts if not m['equivalent'] and m['pool'] == 'train']
        self.evalp = [m['spec'] for m in muts if not m['equivalent'] and m['pool'] == 'eval']
        self.witnesses = np.array(tro['distinct_witnesses'], np.int16)
        self.bps = boundary_points(spec)
        self.BP_S = np.array([b[0] for b in self.bps]); self.BP_V = np.array([b[1] for b in self.bps])
        _, self.ncov_all = obligations_np(spec, np.zeros((1, spec['items']), np.int16))
        self.kind = np.array(['coverage'] * self.ncov_all + ['refutation'] * (len(self.sat) - self.ncov_all))[self.sat]
        self.nob = int(self.sat.sum()); self.ncov = int((self.kind == 'coverage').sum())
        self.Mt = len(self.train); self.nb = len(self.bps)
        self.n_items = spec['items']
        self.cache = {}
        self.rows = np.zeros((1 << 14, self.Mt + self.nb + self.ncov + self.nob), bool)
        self.n = 0

    def describe(self, X):
        ref = outputs(self.spec, X)
        kill = np.stack([(outputs(m, X) != ref).any(1) for m in self.train], 1) if self.train else np.zeros((len(X), 0), bool)
        sc = scores_np(self.spec, X)
        bp = sc[:, self.BP_S] == self.BP_V[None, :]
        ob, _ = obligations_np(self.spec, X)
        ob = ob[:, self.sat]
        mc = ob[:, self.kind == 'coverage']
        return np.concatenate([kill, bp, mc, ob], 1)

    def rows_for(self, X):
        keys = [x.tobytes() for x in X]
        idx = np.empty(len(keys), np.int64); new = {}
        for k, key in enumerate(keys):
            j = self.cache.get(key)
            if j is None:
                j = new.get(key)
                if j is None:
                    j = self.n + len(new); new[key] = j
            idx[k] = j
        if new:
            Xn = np.frombuffer(b''.join(new.keys()), np.int16).reshape(-1, self.n_items)
            while self.n + len(new) > self.rows.shape[0]:
                self.rows = np.concatenate([self.rows, np.zeros_like(self.rows)], 0)
            self.rows[self.n:self.n + len(new)] = self.describe(Xn)
            self.cache.update(new); self.n += len(new)
        return idx

    def score(self, suites):
        P = suites.shape[0]
        idx = self.rows_for(suites.reshape(-1, self.n_items).astype(np.int16)).reshape(P, suites.shape[1])
        cov = self.rows[idx].any(1)
        Mt, nb, nc = self.Mt, self.nb, self.ncov
        uniq = np.array([len(set(r.tolist())) for r in idx])
        return np.stack([cov[:, :Mt].mean(1) if Mt else np.ones(P), cov[:, Mt:Mt + nb].mean(1), cov[:, Mt + nb:Mt + nb + nc].mean(1),
                         uniq, cov[:, Mt + nb + nc:].sum(1)], 1)


# ------------------------------------------------------------------ genotypes
class Raw:
    def __init__(self, spec):
        self.n = spec['items']; self.lo, self.hi = spec['range']; self.W = self.n; self.xl = self.lo; self.xu = self.hi
        self.name = 'raw'

    def decode(self, Xpop):
        return Xpop.reshape(-1, B, self.n).astype(np.int16)

    def random(self, rng, n):
        return rng.integers(self.lo, self.hi + 1, (n, B * self.n))


class Lattice:
    """Per vector and scale: raw sum r and a permutation of the scale's item positions (filling order)."""

    def __init__(self, spec):
        self.spec = spec; self.n = spec['items']; self.lo, self.hi = spec['range']
        self.sc = [np.array(s['items']) - 1 for s in spec['scales'].values()]
        assert sum(len(s) for s in self.sc) == self.n, 'lattice genotype needs every item in a scale'
        self.k = len(self.sc); self.sizes = [len(s) for s in self.sc]
        self.off = np.cumsum([self.k] + self.sizes)[:-1]
        self.W = self.k + self.n; self.xl = 0; self.xu = max(max(self.sizes) * (self.hi - self.lo), max(self.sizes) - 1)
        self.name = 'lattice'

    def random(self, rng, n):
        X = np.zeros((n, B, self.W), int)
        for si, m in enumerate(self.sizes):
            X[:, :, si] = rng.integers(0, m * (self.hi - self.lo) + 1, (n, B))
            X[:, :, self.off[si]:self.off[si] + m] = np.argsort(rng.random((n, B, m)), -1)
        return X.reshape(n, -1)

    def decode(self, Xpop):
        G = Xpop.reshape(-1, B, self.W); n = G.shape[0]
        out = np.full((n, B, self.n), self.lo, np.int16)
        span = self.hi - self.lo
        for si, m in enumerate(self.sizes):
            r = np.clip(G[:, :, si].copy(), 0, m * span)
            perm = np.clip(G[:, :, self.off[si]:self.off[si] + m], 0, m - 1)
            for k in range(m):
                item = self.sc[si][perm[:, :, k]]
                v = np.minimum(span, r)
                np.put_along_axis(out.reshape(n * B, self.n), item.reshape(n * B, 1), (self.lo + v).reshape(n * B, 1), axis=1)
                r = r - v
        return out

    def mutate(self, G, rng):
        n = G.shape[0]
        span = self.hi - self.lo
        for a, b, si in zip(*np.nonzero(rng.random((n, B, self.k)) < 1 / 6)):
            m = self.sizes[si]
            if rng.random() < 0.5 or m < 2:
                G[a, b, si] = np.clip(G[a, b, si] + (1 if rng.random() < 0.5 else -1), 0, m * span)
            else:
                i, j = rng.choice(m, 2, replace=False); o = self.off[si]
                G[a, b, o + i], G[a, b, o + j] = G[a, b, o + j], G[a, b, o + i]
        return G


from pymoo.core.problem import Problem
from pymoo.core.sampling import Sampling
from pymoo.core.crossover import Crossover
from pymoo.core.mutation import Mutation
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.optimize import minimize


class GenSampling(Sampling):
    def __init__(self, geno):
        super().__init__(); self.geno = geno

    def _do(self, problem, n_samples, *args, random_state=None, **kwargs):
        return self.geno.random(random_state, n_samples)


class SuiteCrossover(Crossover):
    def __init__(self, geno):
        super().__init__(2, 2, prob=1.0); self.geno = geno

    def _do(self, problem, X, *args, random_state=None, **kwargs):
        rng = random_state; _, n_m, n_var = X.shape; w = n_var // B
        P1 = X[0].reshape(n_m, B, w).copy(); P2 = X[1].reshape(n_m, B, w).copy()
        C1, C2 = P1.copy(), P2.copy()
        for m in range(n_m):
            if rng.random() < 0.8:
                sw = rng.random(B) < 0.5
                C1[m, sw], C2[m, sw] = P2[m, sw], P1[m, sw]
            else:
                v = rng.integers(B)
                if isinstance(self.geno, Raw):
                    cut = rng.integers(1, self.geno.n)
                    C1[m, v, cut:], C2[m, v, cut:] = P2[m, v, cut:], P1[m, v, cut:]
                elif self.geno.k > 1:
                    cut = rng.integers(1, self.geno.k)
                    a = np.r_[cut:self.geno.k, self.geno.off[cut]:self.geno.W]
                    C1[m, v, a], C2[m, v, a] = P2[m, v, a], P1[m, v, a]
                else:  # single scale: exchange the whole vector
                    C1[m, v], C2[m, v] = P2[m, v].copy(), P1[m, v].copy()
        return np.stack([C1.reshape(n_m, n_var), C2.reshape(n_m, n_var)])


class SuiteMutation(Mutation):
    def __init__(self, geno):
        super().__init__(prob=1.0); self.geno = geno

    def _do(self, problem, X, *args, random_state=None, **kwargs):
        rng = random_state; n = X.shape[0]; g = self.geno
        if isinstance(g, Raw):
            G = X.reshape(n, B, g.n).copy()
            m = rng.random(G.shape) < 1 / g.n
            G[m] = rng.integers(g.lo, g.hi + 1, m.sum())
            rep = rng.random((n, B)) < 1 / B
            G[rep] = rng.integers(g.lo, g.hi + 1, (rep.sum(), g.n))
            return G.reshape(n, -1)
        G = g.mutate(X.reshape(n, B, g.W).copy(), rng)
        rep = np.nonzero(rng.random((n, B)) < 1 / B)
        if len(rep[0]):
            G[rep] = g.random(rng, len(rep[0])).reshape(-1, B, g.W)[:, 0]
        return G.reshape(n, -1)


class SuiteProblem(Problem):
    def __init__(self, geno, feats, constrained):
        super().__init__(n_var=B * geno.W, n_obj=4, n_ieq_constr=1 if constrained else 0, xl=geno.xl, xu=geno.xu, vtype=int)
        self.geno, self.feats, self.constrained = geno, feats, constrained

    def _evaluate(self, X, out, *args, **kwargs):
        m = self.feats.score(self.geno.decode(np.asarray(X).astype(int)))
        out['F'] = np.stack([-m[:, 0], -m[:, 1], -m[:, 2], m[:, 3]], 1)
        if self.constrained:
            out['G'] = (self.feats.nob - m[:, 4])[:, None].astype(float)


def pick(metrics, feasible):
    cand = np.nonzero(feasible)[0] if feasible.any() else np.argsort(-metrics[:, 4])[:1]
    return sorted(cand, key=lambda i: (-metrics[i, 0], -metrics[i, 1], -metrics[i, 2], metrics[i, 3]))[0]


CONFIGS = {'B1': ('random', 'raw', False), 'B2': ('nsga2', 'raw', False), 'A1p': ('nsga2', 'lattice', False),
           'A3p': ('nsga2', 'raw', True), 'B3': ('nsga2', 'lattice', True), 'LSR': ('hc', 'raw', False),
           'LSLZ': ('hc', 'lattice', True), 'LSRZ': ('hc', 'raw', True)}


def run(spec, outdir, config, seed, feats=None):
    search, gname, constrained = CONFIGS[config]
    feats = feats or Features(spec, outdir)
    geno = Raw(spec) if gname == 'raw' else Lattice(spec)
    t0 = time.time()
    if search == 'random':
        rng = np.random.default_rng(seed); best = bm = None
        for _ in range(BUDGET // 500):
            S = geno.decode(geno.random(rng, 500)); m = feats.score(S); i = pick(m, np.ones(len(m), bool))
            k = (-m[i, 0], -m[i, 1], -m[i, 2], m[i, 3])
            if best is None or k < (-bm[0], -bm[1], -bm[2], bm[3]):
                best, bm = S[i].copy(), m[i].copy()
        suite, n_eval = best, BUDGET
    elif search == 'nsga2':
        prob = SuiteProblem(geno, feats, constrained)
        alg = NSGA2(pop_size=POP, sampling=GenSampling(geno), crossover=SuiteCrossover(geno), mutation=SuiteMutation(geno),
                    eliminate_duplicates=False)
        res = minimize(prob, alg, ('n_eval', BUDGET), seed=seed, verbose=False)
        X = res.pop.get('X').astype(int); S = geno.decode(X); m = feats.score(S)
        feas = (feats.nob - m[:, 4] <= 0) if constrained else np.ones(len(m), bool)
        suite, n_eval = S[pick(m, feas)], res.algorithm.evaluator.n_eval
    else:
        rng = np.random.default_rng(seed); mut = SuiteMutation(geno)
        key = (lambda m: ((-m[4], -m[0], -m[1], -m[2], m[3]) if constrained else (-m[0], -m[1], -m[2], m[3])))
        x = geno.random(rng, 1); m = feats.score(geno.decode(x))[0]; n_eval = 1; LAM = 50
        while n_eval + LAM <= BUDGET:
            Y = mut._do(None, np.repeat(x, LAM, 0), random_state=rng)
            M = feats.score(geno.decode(Y)); n_eval += LAM
            i = min(range(LAM), key=lambda j: key(M[j]))
            if key(M[i]) <= key(m):
                x, m = Y[i:i + 1].copy(), M[i]
        suite = geno.decode(x)[0]
    dt = time.time() - t0
    return dict(config=config, seed=seed, n_eval=int(n_eval), seconds=round(dt, 2), suite=np.asarray(suite).astype(int).tolist())


# ------------------------------------------------------------------ evaluation of a final suite
def minimise(rows):
    target = rows.any(0); covered = np.zeros_like(target); keep = []
    while (covered != target).any():
        gain = (rows & ~covered).sum(1); i = int(np.argmax(gain)); keep.append(i); covered |= rows[i]
    return sorted(keep)


def evaluate(spec, feats, suite):
    S = np.array(suite, np.int16).reshape(-1, spec['items'])
    rows = feats.rows[feats.rows_for(S)]
    Mt, nb, nc = feats.Mt, feats.nb, feats.ncov
    ob = rows[:, Mt + nb + nc:].any(0)
    ref = outputs(spec, S)
    ev = np.mean([(outputs(m, S) != ref).any(1).any() for m in feats.evalp]) if feats.evalp else float('nan')
    tr = rows[:, :Mt].any(0).mean() if Mt else float('nan')
    return dict(obligations=ob.astype(int).tolist(), kind=feats.kind.tolist(), all_coverage=bool(ob[feats.kind == 'coverage'].all()),
                all_refutation=bool(ob[feats.kind == 'refutation'].all()), all_obligations=bool(ob.all()),
                refutation_covered=int(ob[feats.kind == 'refutation'].sum()), ms_heldout=float(ev), ms_train=float(tr),
                bcov=float(rows[:, Mt:Mt + nb].any(0).mean()), mcdc=float(rows[:, Mt + nb:Mt + nb + nc].any(0).mean()),
                minimised_size=len(minimise(rows)), unique=len(set(map(bytes, S))))


def _job(args):
    spec_path, outdir, cfg, seed = args
    spec = json.load(open(spec_path))
    global _FEATS
    try:
        _FEATS
    except NameError:
        _FEATS = {}
    f = _FEATS.get(spec_path) or Features(spec, outdir); _FEATS[spec_path] = f
    r = run(spec, outdir, cfg, seed, f)
    r.update(evaluate(spec, f, r['suite']))
    os.makedirs(os.path.join(outdir, 'runs'), exist_ok=True)
    json.dump(r, open(os.path.join(outdir, 'runs', '%s_%02d.json' % (cfg, seed)), 'w'))
    return cfg, seed, r['seconds'], r['all_obligations'], r['refutation_covered']


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'mutants':
        build_pool(sys.argv[2], sys.argv[3])
    elif cmd == 'run':
        print(_job((sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]))))
    elif cmd == 'batch':
        from multiprocessing import Pool
        sp, od, cfgs, a, b, npr = sys.argv[2], sys.argv[3], sys.argv[4].split(','), int(sys.argv[5]), int(sys.argv[6]), int(sys.argv[7])
        jobs = [(sp, od, c, s) for c in cfgs for s in range(a, b + 1)
                if not os.path.exists(os.path.join(od, 'runs', '%s_%02d.json' % (c, s)))]
        with Pool(npr) as p:
            for r in p.imap_unordered(_job, jobs):
                print(*r, flush=True)
