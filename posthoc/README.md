# Post hoc analyses (release v1.1.0)

These analyses were added after the main analysis, following internal review. They are exploratory and are reported
as post hoc in Sections 9.2, 9.5 and 9.6 of the article. No result of release v1.0.0 was changed.

The survivor review of S2 mutant 172 was corrected from `equivalent` to `not_observable` in v1.1.0 (see the main
README); `kappa_venu.json` and `irr_extra.json` were recomputed with the corrected label. No MS value changes.

| Script | Article | Output in `results/` |
|---|---|---|
| `seeded_baselines.py <repo> <out>` | §9.2, Table 8 (B1+W, B2+W, B2+W43) | `seeded_baselines.json`, `seeded_stats.json` |
| `local_search.py <repo> <outdir> <LS-R\|LS-RZ\|LS-LZ> <seed>` | §9.6, Table 13 (hill climbing, GA budget) | `runs_local_search/*.json` (90 runs, seeds 1-30) |
| `eval_extra.py <repo> <ls_dir> <unused> <out>` | §9.6, Table 13 (MS@k, NAPFD) | `eval_extra.json` |
| `summ_extra.py <eval_extra.json> <out>` | §9.6, Table 13 (medians, MWU, A12, Holm) | `extra_summary.json` |
| `s2_kappa.py`, `irr_extra.py <labels.xlsx> <data/s2_labels.json> <data/evaluation.json> <out>` | §9.5, Table 12 | `kappa_venu.json`, `irr_extra.json` |
| `mutator_predictability.py <labels.xlsx> <data/s2_labels.json> <out>` | §9.5 (83.1% from mutator type) | `mutator_predictability.json` |
| `transfer_venu.py <repo> <labels.xlsx> <out>` | §9.5 (macro-F1 0.811 vs 0.544) | `transfer_venu.json` |
| - | §9.5 (out-of-domain check, 20,000 invalid vectors) | `s2_survivors_out_of_domain.json` |

`<labels.xlsx>` is `data/s2_second_rater_labels.xlsx`: the independent second rating (V. S. K.) of the 178 S2 mutants
and the 22 survivors. The code fragments and the free-text notes of the rater are removed because they quote
production code; IDs, line numbers, mutator types and labels are kept.

Scripts that execute S2 mutants (`eval_extra.py` for the S2 columns, `transfer_venu.py`) need the private S2 module
(`s2/src`, `s2/reports`), which is not released. Every S2 value they produce is included in `results/`.
