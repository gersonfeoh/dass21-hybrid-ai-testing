"""Post hoc local-search baselines with the budget of the GA (2 x 10^4 suite evaluations).
Sampled steepest-ascent hill climbing: from one random suite, each step draws 50 neighbours with the
GA's own mutation operator, moves to the best neighbour if it is not worse (lexicographic key as in
ga.pick: obligations met [constrained only], training MS, boundary coverage, MC/DC, fewer unique vectors).
Usage: python local_search.py <repo> <outdir> <config: LS-R | LS-LZ> <seed>"""
import sys, os, json, time, numpy as np
REPO, OUT, CFG, SEED = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
sys.path.insert(0, REPO); sys.path.insert(0, os.path.join(REPO, 'article1')); os.chdir(REPO)
import ga
geno = ga.Raw if CFG in ('LS-R', 'LS-RZ') else ga.Lattice
constrained = CFG in ('LS-LZ', 'LS-RZ')
_, train = ga.load_pools(); feats = ga.Features(train)
rng = np.random.default_rng(SEED); mut = ga.SuiteMutation(geno)
def key(m):
    k = (-m[0], -m[1], -m[2], m[3])
    return ((-m[4],) + k) if constrained else k
t0 = time.time()
x = geno.random(rng, 1); m = feats.score(geno.decode(x))[0]; n_eval = 1
LAM = 50
while n_eval + LAM <= ga.BUDGET:
    X = np.repeat(x, LAM, 0)
    Y = mut._do(None, X, random_state=rng)
    M = feats.score(geno.decode(Y)); n_eval += LAM
    i = min(range(LAM), key=lambda j: key(M[j]))
    if key(M[i]) <= key(m):
        x, m = Y[i:i + 1].copy(), M[i]
suite = geno.decode(x)[0]
r = dict(config=CFG, seed=SEED, n_eval=int(n_eval), seconds=round(time.time() - t0, 2), train_ms=float(m[0]), bcov=float(m[1]),
         mcdc=float(m[2]), unique=int(m[3]), obligations=int(m[4]), suite=suite.astype(int).tolist())
json.dump(r, open(os.path.join(OUT, '%s_%02d.json' % (CFG, SEED)), 'w'))
print(CFG, SEED, r['seconds'], r['train_ms'], r['obligations'])
