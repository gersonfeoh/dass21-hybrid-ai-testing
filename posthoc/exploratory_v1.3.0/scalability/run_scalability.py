"""Runs scalability.py for S in 1..32 scales and n in {10, 20} items, 3 fresh processes per point, one at a time."""
import csv, json, statistics as st, subprocess, sys, os
here = os.path.dirname(os.path.abspath(__file__)); rows = []
for S in (1, 2, 4, 8, 16, 32):
    for n in (10, 20):
        rs = [json.loads(subprocess.run([sys.executable, here + '/scalability.py', str(S), str(n)], capture_output=True, text=True, check=True).stdout) for _ in range(3)]
        r = dict(rs[0]); r['total_s'] = st.median(x['total_s'] for x in rs); r['total_s_max'] = max(x['total_s'] for x in rs)
        r['max_query_ms'] = max(x['max_query_ms'] for x in rs); r['count_s'] = st.median(x['count_s'] for x in rs); rows.append(r)
        print({k: r[k] for k in ('scales', 'items', 'conditions', 'properties', 'coverage', 'refutation', 'refutation_sat', 'witnesses', 'max_query_ms', 'count_s', 'total_s', 'total_s_max', 'share')}, flush=True)
with open(sys.argv[1], 'w', newline='') as f:
    w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
