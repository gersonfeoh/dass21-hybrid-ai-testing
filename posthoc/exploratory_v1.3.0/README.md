# Exploratory additions of release v1.3.0

Added after the pre-registered replication. Nothing here is pre-registered; the rules in `public_rules/` were read in
the source code before the tool was run, so those results are descriptive.

| Folder | Content |
|---|---|
| `h1_permutation/` | Exact one-sided permutation test for H1 (86 of 5,040 orders, p = 0.017): `python h1_exact_permutation.py ../../../preregistration/replication_v1/results/hypotheses.json` |
| `scalability/` | Cost of the derivation on synthetic rule sets of 1 to 32 scales with 10 or 20 items. `scalability.py S n`, `run_scalability.py out.csv` (three runs per point), `check_count.py` (the linear counter equals the frozen one on the seven study specifications). Timings are machine-dependent; `total_s` and `count_s` are medians, `max_query_ms` is the maximum of three runs. |
| `public_rules/` | PHQ-9 code of OpenEMR 8.0.0 and psytools 0.6.4 on all 262,144 response vectors, and the specification and tool output for "lowest severity label implies item 9 = 0". The third-party files are not included. |
| `s2_exhaustive/` | Per-mutant result of the exhaustive component-wise check of the S2 mutants on the valid domain. `component` is null for mutants outside the five components (none of them is a survivor). The checking script contains fragments of the private production source and is not released. |

Third-party inputs of `public_rules/`:

- OpenEMR 8.0.0 (GPL-3), `interface/forms/phq9/report.php` (SHA-256 42eccb035990662c9716a9500f48018f2896857e08aa64846328678bc33a83ab)
  and `phq9_javasrc.js` (SHA-256 1833049a2797b0522d44cdb9a0a895a6dd1221f2da1e89e6d51a3000f529f7dd)
- psytools 0.6.4 (npm; code under MIT)

`openemr_report.php` and `openemr_form.js` run these files with stubbed framework calls; the scoring code is unmodified.
