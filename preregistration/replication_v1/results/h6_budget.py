# H6 driver: archived ga.py (Zenodo v1.1.0, unchanged) with BUDGET = 10^5, configuration B2, seeds 1-30.
import sys, os, json
from multiprocessing import Pool
ZEN = '/home/user/zen/dass21-hybrid-ai-testing'
OUT = '/home/user/rev/tool/exp/dass21_budget'

def job(seed):
    sys.path.insert(0, ZEN)
    import ga
    ga.BUDGET = 100000
    f = os.path.join(OUT, 'B2_%02d.json' % seed)
    if os.path.exists(f):
        return seed, 'exists'
    r = ga.run('B2', seed, 50)
    json.dump(r, open(f, 'w'))
    return seed, r['seconds'], r['n_eval'], r['obligations']

if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 3) as p:
        for r in p.imap_unordered(job, range(1, 31)):
            print(*r, flush=True)
