# Verification scripts

| Script | What it checks | Needs | Result on the final manuscript |
|---|---|---|---|
| `scripts/verify_manuscript_numbers.py MAIN_TEX results scripts/fig2_labels.json` | numbers in tables, figures and prose against the stored release artifacts, including the follow-up sections (matched-edit tables and intervals, pilot table, length baseline recomputation, cluster results, MDE table) | standard library | 425 passed, 0 failed, 3 not checked |
| `scripts/verify_statistics.py results/compact_outcomes.npz results MAIN_TEX` | independent recomputation of the statistics from per-pair outcomes: pair-level tests, Holm families, bootstrap, Friedman/Nemenyi, ranking-share tests, cluster and sign-flip results, IUT, MDE | numpy, scipy | 656 passed, 0 failed |

The three items `verify_manuscript_numbers.py` reports as not checked are covered elsewhere or have no numbers: the Holm-adjusted ranking-share p values and the RQ1-RQ3 tables are recomputed from per-pair outcomes in `verify_statistics.py`; Table `tab:rq4` is compared there with `results/preservation.json` (the stored output of the original preservation audit, not re-measured); the study-design figure has no numeric content. None is an unverified claim in the paper.

`compact_outcomes.npz` is derived from `results/raw.tar.gz` by `scripts/build_compact_outcomes.py`. Resampling uses fixed seeds (`numpy.random.default_rng(0)`, 10,000 resamples) and the p-value floor is 1e-4.
