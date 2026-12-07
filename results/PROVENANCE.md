# Provenance of derived result files

Raw experimental results (`results/raw.tar.gz`, `results/logs`, `results/preservation*.json`, `results/analysis*`) were not modified.

## Replaced files (2026-11-29/30)

| File | Produced by | Replaces |
|---|---|---|
| `failure/failure_chrono.json`, `failure/failure_random.json` | `scripts/failure_analysis.py --setting {chrono,random} --results-dir results` | outputs of the Slurm job `static_and_failure.sbatch` (2026-10-01), in which the UniXcoder window statistics fell back silently to a regex proxy and the bag-of-tokens refit statistics came from an environment that could not be reproduced |
| `sensitivity_bow_chrono.json` | `scripts/sensitivity_bow.py` (default threads) | earlier output whose refit differed from the stored scores by up to 24.6 in score; its environment was not recorded and it could not be reproduced under the pinned versions |

The superseded files are not part of this repository, because no reported number uses them. Their SHA-256 values are: `failure_chrono.json` `1198590609488033dae2b50283bd04980aa7608fb07450f30a154e29e1574175`, `failure_random.json` `ee79e959b0f00d194a83bbbffeac7406fcfad0caaa8b8498b617edaa372ea1d9`, `sensitivity_bow_chrono.json` `64725541b48b06d82aa1f23adf0a7e18cdb8d409c124acf71dbc50c001eb21c6`.

## Environment of the replacement run

Run `audit_pinned_20261129_184144`, Slurm job 419968, one node, 8 CPUs, 32 GB, no GPU, `HF_HUB_OFFLINE=1`.

- Python 3.11.13, Linux 4.18 (el8), glibc 2.28
- numpy 1.26.4, scipy 1.14.1, scikit-learn 1.5.2, pandas 2.2.2, transformers 4.44.2, tokenizers 0.19.1, huggingface_hub 0.24.6, torch 2.4.1+cu121 (`audit_pinned_20261129/preflight.txt`, `pip_freeze.txt`)
- Tokenizers, loaded from the pinned snapshots (`configs/revisions.lock.json`):
  - `microsoft/codebert-base` at `3b0952feddeffad0063f274080e3c23d75e7eb39` (RobertaTokenizerFast, vocab 50265, vocab sha256[:16] `d414d3302369632c`)
  - `microsoft/unixcoder-base` at `5604afdc964f6c53782a6813140ade5216b99006` (RobertaTokenizerFast, vocab 51416, vocab sha256[:16] `471111d35f0ee1f7`)
- Deviation from the original environment: `refs/main` files were created by hand in the Hugging Face cache for both models, pointing at the pinned commits, so that `from_pretrained("<repo id>")` resolves offline to the pinned snapshot. No other change. A job self-check failed the run if either encoder's `tokenizer` field was `regex proxy`; it passed.
- Scripts were unmodified apart from the copy of `scripts/sensitivity_bow.py` used in the audit (identical content; the output path is an argument).

## Threading and convergence

The bag-of-tokens model is a logistic regression fit with L-BFGS (`max_iter=2000`). The solver stops at the iteration limit (scikit-learn `ConvergenceWarning`, `STOP: TOTAL NO. of ITERATIONS REACHED LIMIT`, see the logs in this folder), so the fitted weights depend on floating-point summation order and therefore on BLAS threading and hardware.

- Default threads (used for `sensitivity_bow_chrono.json` and the failure files): the clean refit reproduces the stored scores to within 5e-7.
- One thread (`audit_pinned_20261129/sens_1_thread/`): the clean refit differs from the stored scores by up to 16.1 (318 wins instead of 320; ranking share 0.753; pair-correct 45 pairs).
- The original thread count and CPU model of the 2026-10-01 job were not recorded, so the differences between the old and the new failure-analysis weights cannot be attributed to a cause.
- All paper claims that depend on stored scores (clean ranking share 0.757, pair counts) use the stored predictions in `results/raw` and are not affected.

## Not rerun

- `sensitivity_bow.py` on the random split (the script reads the chronological stored scores).
- Matched-edit runs for CodeBERT, UniXcoder, Qwen2.5-Coder, flawfinder and cppcheck (not part of the release).
- Encoder, Qwen and static-analyser raw runs (not part of this audit; their stored results are those in `results/raw.tar.gz`).

## Other files in `audit_pinned_20261129/`

`independent_window_check.json` recomputes the window statistics directly from the pinned tokenizer snapshots and reports the regex-proxy value beside the model-token value. `input_checksums.sha256` lists the inputs read. Host name, user name and home paths were replaced by placeholders in the logs.

## Classes of results and where they are

| Class | Item | In the paper | Where |
|---|---|---|---|
| Original | 140 encoder jobs (v2), bag-of-tokens, Qwen2.5-Coder, flawfinder, cppcheck, both splits | yes | `results/raw.tar.gz` |
| Original | Encoder pilot used to choose the v2 settings (14 validation-only jobs, seed 0) | yes | `results/pilot_original/` (JSON, logs, `PILOT_SUMMARY.md`) |
| Post hoc, in the original paper | within-pair null, ranking share, length baseline, failure analysis, bag-of-tokens matched edits and ablations | yes | `results/pair_level_baselines.json`, `results/failure/`, `results/sensitivity_bow_chrono.json` |
| Follow-up analyses (post hoc, added after review) | length baseline recomputed from raw PrimeVul; project-clustered bootstrap and sign-flip tests; length-versus-detector tests (intersection-union); minimum detectable effects | yes, labelled as follow-up | `results/length_baseline_recompute.json`, `results/pair_metadata.csv`, `results/added_analyses/` |
| Follow-up experiments (HPC, 2026-11-30) | matched-edit retrain of CodeBERT and UniXcoder (10 runs); 30-epoch validation-only pilot (4 runs) | yes, labelled as follow-up | `results/added_experiments/`, `docs/ADDED_EXPERIMENTS.md` |
| **Incomplete, excluded** | partial matched-edit runs of 14 October 2026 | **no** | `results/partial_run_20261014/` |

## The 14 October 2026 partial run (disclosure)
An earlier attempt at a matched-edit control was started on 14 October 2026 and stopped before it finished. It is not a completed experiment and no result of it is used in the paper or in any analysis in this repository. Its configuration used gradient accumulation of 4 (effective batch 64) where the original runs and the later retrain used 1, covered only some encoder seeds (CodeBERT chronological seeds 1-3, random seeds 0, 1, 2, 4; UniXcoder partial; bag-of-tokens, flawfinder and cppcheck seed 0), produced no Qwen2.5-Coder output, and failed for the remaining seeds with offline model-cache errors. It has no independent-edit scores from the same trained models and therefore cannot support a matched-versus-independent contrast. Its matched-condition results were not inspected before the pre-specified retrain was run. Only the configuration, a code diff, logs and the raw output files are archived, for transparency (`results/partial_run_20261014/README.md`).

## Follow-up experiments: operations and protocol notes
- Matched-edit retrain: Slurm job 420262 (first attempt; 4 of 10 tasks finished) and 420278 (tasks 2, 3, 6-9 re-run in full). The first attempt lost tasks to a home-directory quota overrun and to a SIGPIPE in the batch script; the affected outputs were deleted and the tasks re-run from scratch. No result was affected. Pilot: job 420279.
- Protocol changes were additive and did not alter training or analysis: read-only observers around the unmodified `train_predict` save checkpoints, validation predictions and environment metadata (`matched_edit_encoders/ckpt_capture.py`); the pilot is run by `encoder_training_pilot/run_pilot_ckpt.py` with `skip_test=True` and never opens the test split; `lscpu` output is recorded in each `seed_*_env.json`.
- Fixed before the pilot: "validation ranking share rises" means the mean ranking share at the best-AUC epoch exceeds the 10-epoch mean (CodeBERT 0.5777, UniXcoder 0.6127); 10-epoch baselines are recomputed from `results/raw` (AUC 0.5328 and 0.5730).
- Validity gate of the matched-edit retrain: bit-identical clean predictions and scores for all ten runs; passed.

## Processed data and raw snapshot
`scripts/prepare_data.sh` downloads the pinned PrimeVul snapshot (`colin/PrimeVul`, revision `4fd7158322872d711e90f091dbd8673ef32cb1be`, MIT licence) into `data/raw/`; it is not stored in the repository and is required by `scripts/recompute_length_baseline.py` and `src.data.prepare`). The processed data (about 1.1 GB) is not stored; `results/processed_data_sha256.txt` lists its SHA-256 values. Regeneration with `python -m src.data.prepare [--split-mode random]` from `data/raw` was run on 2026-11-30 with the release code and reproduced train, valid and test bit for bit in both settings.

## Anonymisation
User name, host names, e-mail domain and home-directory paths were replaced by placeholders (`user`, `hpc-*-node`, `example.edu`, `/path/to/...`) in logs, environment files and batch scripts. The cluster account name and the numeric Slurm user and group IDs in the environment files are replaced by `REDACTED` (the IDs on 2026-12-01, before publication), and archive members carry numeric owner 0 (the member contents of the three archives are byte-identical to the originals). Only metadata strings were changed; no numerical content.
