# vulnobf

Replication package for the paper

> Obieda Ananbeh and Dafer Alali. *Beyond Accuracy: A Pair-Level Evaluation of Vulnerability Detectors under Code Obfuscation on PrimeVul.

The paper asks how much pair-level signal vulnerability detectors hold on clean PrimeVul vulnerable/patched pairs, and how code obfuscation changes that signal. This repository has the code for the obfuscation operators, normalizers, detectors and analyses, the stored per-pair results of every run, and scripts that check the numbers in the paper against those results.

## Main results

- On clean code, only CodeBERT, UniXcoder and the bag-of-tokens model beat a within-pair permutation null, and only by 0.02 to 0.05 in pair-correct rate (observed 0.057 to 0.117). Qwen2.5-Coder, flawfinder and cppcheck do not differ from the null.
- A rule that flags the shorter function of each pair ranks 0.848 (chronological) and 0.862 (random split) of pairs correctly. The best detector, the bag-of-tokens model, reaches 0.757 and 0.711. The lead holds when projects, not pairs, are resampled.
- Pair-level exact McNemar tests (Holm within detector) find one operator effect on the chronological split and four on the random split. Three of these five remain when projects are resampled. Three of the effects raise the pair-correct rate rather than lower it.
- Matched edits remove part of the bag-of-tokens ranking loss. For CodeBERT and UniXcoder no matched-versus-independent difference survives correction, but differences of about 0.03 in pair-correct are not excluded.
- Held-out-operator training gives no detectable benefit, and normalization restores only the one clearly affected condition (string encoding against the bag-of-tokens model).

## Research questions

- **RQ1.** How much does each operator change the accuracy, F1, pair-correct rate and pair ranking share of a detector trained on clean code?
- **RQ2.** When four operators are in training and the fifth is held out, is the pair-correct rate on the fifth higher than with clean-only training?
- **RQ3.** How much of any change does a generic normalizer (N1) or the operator-aware normalizer (N2) recover, measured against the normalized clean condition?
- **RQ4.** What share of functions does each operator change, and what share of the changed functions passes the structural and compile checks?

The planned rule was to interpret RQ1 to RQ3 only where the clean pair-correct rate is above 0.25. No detector met it, so the pair-level tests are reported in full and labelled exploratory. Why the clean baseline is weak is covered descriptively in the Failure Analysis section of the paper.

## Study design

**Data.** PrimeVul paired files from the Hugging Face mirror `colin/PrimeVul` (MIT licence, revision pinned in `configs/revisions.lock.json`). Two settings:

| Setting | Train pairs | Valid pairs | Test pairs |
|---|---|---|---|
| Chronological (published split) | 3,784 | 480 | 435 |
| Random pair split (80/10/10, seed 0) | 3,759 | 470 | 470 |

Rows are paired by adjacency (vulnerable, then patched). A pair is kept when the targets are (1, 0) and the project matches. The 5 dropped pairs and the 14 commit-mismatched pairs (12 train, 2 test) are listed in `results/pairing_exceptions.json`. Condition names of the random setting end in `__rnd`.

**Operators** (lexer-based, not syntax-tree-based): identifier renaming, string encoding, dead code, opaque predicates, flattening (a single-state dispatcher, so a weak form of control-flow flattening), and the composition of all five. The vulnerable and patched member of a pair get independent random edits; a matched-edit variant uses one shared key per pair.

**Normalizers.** N1 is generic (comments and whitespace, constant conditions and dead blocks, hexadecimal string escapes, local identifiers). N2 does the same after unwrapping the single-state dispatcher. Each of the 7 code variants is scored raw, after N1 and after N2: 21 test conditions per detector.

**Detectors** (six, from four classes):

| Detector | Setup |
|---|---|
| CodeBERT, UniXcoder | Fine-tuned, first 512 tokens, lr 2e-5, 10 epochs (primary run, `__v2` configs), 5 seeds, regimes T0, Tall and five leave-one-operator-out `Tho_*`. The first run (3 epochs, no `__v2` suffix) is reported as an undertrained baseline. |
| Qwen2.5-Coder-7B-Instruct | Zero-shot, 4-bit NF4, inputs cut at 2,048 tokens, score = logit(Yes) minus logit(No). |
| Bag-of-tokens | Logistic regression over lexer token counts, regimes T0 and Tall. |
| flawfinder 2.0.20, cppcheck 2.18.1 | Rule-based; flag rules fixed in `src/models/static_tools.py`. |

**Metrics.** Accuracy, F1 and AUC over functions; the four PrimeVul pair outcomes (pair-correct, both flagged, both benign, reversed); the within-pair permutation null 0.5(1 - s); the threshold-free pair ranking share; and the length baseline. The null, the ranking share and the length baseline were added after the first results and are labelled post hoc in the paper.

**Statistics.** Pair-level exact McNemar tests with Holm correction within detector; paired bootstrap over pairs (10,000 resamples, seed 0); exact binomial test against the within-pair null; difference-in-differences against the normalized clean condition for RQ3; Friedman with Nemenyi and Cliff's delta across encoder conditions. Follow-up analyses add project-clustered bootstrap and sign-flip tests, an intersection-union test for the length rule, and minimum detectable effects.

## Repository layout

    src/obf                   lexer, operators, normalizers
    src/data                  PrimeVul download, pairing and splits
    src/models                encoder.py, llm.py, bow.py, static_tools.py
    src/eval                  metrics and statistics
    scripts                   running, analysis, figures and verification scripts
    configs                   one YAML per condition (base.yaml holds shared settings); configs/pilot for the encoder pilot
    slurm                     batch scripts used on the cluster
    tests                     operator, chunking and smoke tests, synthetic fixtures
    results                   stored results and analysis outputs (see below)
    matched_edit_encoders     follow-up experiment: matched-edit retraining of the encoders
    encoder_training_pilot    follow-up experiment: 30-epoch validation-only pilot
    audit                     pinned-environment audit scripts
    docs                      follow-up experiment notes, verification notes and outputs

## Setup

Python 3.11. A GPU is needed only to retrain the encoders or score Qwen2.5-Coder.

    python3.11 -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt
    pip install flawfinder                 # static analysers
    conda install -c conda-forge cppcheck  # or any cppcheck 2.18.x on PATH
    python tests/test_operators_gcc.py     # needs gcc; expect "286 variants tested, 0 failures"

## Data

PrimeVul is not stored in this repository. `scripts/prepare_data.sh` downloads it and builds every variant:

    bash scripts/prepare_data.sh                       # chronological split (data/processed)
    python -m src.data.prepare --split-mode random     # random pair split (data/processed_random)

The first command writes `configs/revisions.lock.json`, downloads the three paired files (`primevul_{train,valid,test}_paired.jsonl`) from `colin/PrimeVul` at the pinned revision `4fd7158322872d711e90f091dbd8673ef32cb1be` into `data/raw/` (Hugging Face cache layout), and builds the obfuscated and normalized variants on the CPU. It needs network access to Hugging Face. The processed data is about 1.1 GB; `results/processed_data_sha256.txt` lists the expected SHA-256 values, and regeneration with the code in this repository reproduces them bit for bit. `scripts/recompute_length_baseline.py` also reads the files in `data/raw/`.

## Reproducing the paper

The stored raw results (one JSON per run and seed, with per-pair scores and predictions) are packed in `results/raw.tar.gz` (about 35 MB; 550 MB unpacked). To analyse them without rerunning anything:

    tar xzf results/raw.tar.gz -C results
    python scripts/analyze.py                         # chronological split, primary encoder run
    python scripts/analyze.py --setting random
    python scripts/analyze.py --encoder-run v1        # first encoder run, for the comparison table
    python scripts/failure_analysis.py --setting chrono --results-dir results
    python scripts/failure_analysis.py --setting random --results-dir results
    python scripts/pair_level_baselines.py            # within-pair null, exact tests, length baseline
    python scripts/pair_level_rq1.py                  # pair-level McNemar tests for RQ1

To rerun the experiments from scratch:

    python scripts/make_configs.py                    # first-run configs (already in configs/)
    python scripts/make_configs.py --v2 --mode head --lr 2e-5 --epochs 10   # primary encoder configs
    python scripts/make_configs.py --static           # flawfinder / cppcheck configs
    sbatch slurm/run_shard.sbatch                     # encoders, bag-of-tokens, Qwen (3 array tasks x 4 GPUs)
    sbatch slurm/static_and_failure.sbatch            # static analysers and failure analysis (CPU)
    bash scripts/package_results.sh                   # pack raw results, logs and an environment snapshot

Edit the partition, GPU count and time limits in `slurm/*.sbatch` for your cluster. Without Slurm, use `bash scripts/run_all.sh` (one job per GPU, resumable; environment variables `SHARD=i/n`, `GPUS=0,1`, `ONLY=regex`). The pilot used to choose the primary encoder settings is `slurm/pilot.sbatch`.

The McNemar columns that `analyze.py` writes (`rq1_drops.csv`, `summary.md`, `rq1.tex`) are on function-level accuracy, a secondary output. The pair-level tests reported in the paper come from `pair_level_baselines.py`, `pair_level_rq1.py` and `verify_statistics.py`.

## Where each result comes from

| Paper section | Files |
|---|---|
| Experimental Setup: Data | `src/data/prepare.py`, `results/pairing_exceptions.json`, `scripts/diagnose_pairs.py` |
| Results: The clean baseline is small and threshold-fragile | `results/analysis*/summary.md`, `results/pair_level_baselines.json`, `results/length_baseline_recompute.json`, `results/added_analyses/` |
| Results: Encoder training: first run and primary configuration | `results/analysis_v1/`, `results/analysis_random_v1/`, `results/pilot_original/`, `results/added_experiments/pilot30/` |
| Results: RQ1 | `results/rq1_pair_level.csv`, `results/analysis*/rq1_drops.csv`; project-clustered check in `results/added_analyses/` |
| Results: RQ2 and RQ3 | `results/analysis*/rq2_transfer.csv`, `results/analysis*/rq3_normalization.csv`; pair-level tests recomputed by `scripts/verify_statistics.py` |
| Results: RQ4: preservation and truncation | `results/preservation.json`, `results/preservation_random.json`, `results/analysis*/truncation.csv`, `tests/test_operators_gcc.py`, `tests/c_cases.py` |
| Results: Post hoc: threshold-free pair ranking | `results/analysis*/posthoc_pair_ranking.csv` |
| Failure Analysis | `results/failure/failure_{chrono,random}.json`; length figure by `scripts/make_fig3.py` |
| Failure Analysis: Sensitivity of the bag-of-tokens results | `results/sensitivity_bow_chrono.json` (`scripts/sensitivity_bow.py`); encoder matched edits in `results/added_experiments/matched_encoders/` |
| Discussion: Effect sizes and equivalence | `results/added_analyses/cluster_and_sensitivity.json` (`scripts/cluster_and_sensitivity.py`) |

`results/supplementary/pair_outcomes_T0.csv.gz` has one row per function, condition, seed and detector for the T0 regime, for readers who want the per-pair outcomes without unpacking the raw archive. `results/PROVENANCE.md` says which files were regenerated and how; `results/REPRODUCIBILITY.md` records software, hardware, seeds and what a rerun can and cannot reproduce.

## Follow-up experiments and analyses

These were added after the first full draft was reviewed. They are labelled as follow-ups in the paper and did not change any original result. Details and rerun instructions are in `docs/ADDED_EXPERIMENTS.md`.

- **Matched-edit retraining of CodeBERT and UniXcoder** (`matched_edit_encoders/`, outputs in `results/added_experiments/matched_encoders/`). T0 regime, chronological split, seeds 0 to 4. The retrained models reproduced the stored clean predictions and scores exactly. No matched-versus-independent difference survives Holm correction (smallest adjusted p 0.064 and 0.070). `scripts/matched_encoder_intervals.py` writes the project-clustered intervals.
- **30-epoch validation-only pilot** (`encoder_training_pilot/`, outputs in `results/added_experiments/pilot30/`). The pre-specified rule (a gain of at least 0.02 in mean best validation AUC plus a higher ranking share) was not met, so no 30-epoch test run was made. The pilot never reads the test split.
- **Length baseline recomputed from raw PrimeVul** with a separately written tokeniser (`scripts/recompute_length_baseline.py`, `results/length_baseline_recompute.json`).
- **Project-clustered inference, intersection-union test and minimum detectable effects** (`scripts/cluster_and_sensitivity.py`, `results/added_analyses/`).

The two analysis scripts take their inputs as arguments:

    python scripts/recompute_length_baseline.py data/raw/datasets--colin--PrimeVul/snapshots/4fd7158322872d711e90f091dbd8673ef32cb1be \
        data/processed data/processed_random results/length_baseline_recompute.json --meta-csv results/pair_metadata.csv
    python scripts/cluster_and_sensitivity.py results/compact_outcomes.npz results/pair_metadata.csv \
        results/added_analyses/cluster_and_sensitivity.json

## Incomplete earlier run (14 October 2026), excluded

A first attempt at a matched-edit control was started on 14 October 2026 and stopped before it finished. It used gradient accumulation of 4 (the original runs and the later retraining used 1), covers only some seeds and produced no Qwen2.5-Coder output. It is not a completed experiment and no reported analysis uses it. Its configuration, code diff, logs and raw outputs are kept in `results/partial_run_20261014/` for transparency, as stated in the paper.

## Verification

Two scripts check the manuscript against the stored results. Neither needs a GPU.

    tar xzf results/raw.tar.gz -C <scratch>                     # unpack outside results/
    python scripts/build_compact_outcomes.py <scratch>/raw results/compact_outcomes.npz   # optional; the packed copy is already in results/
    python scripts/verify_manuscript_numbers.py MAIN_TEX results scripts/fig2_labels.json   # standard library only
    python scripts/verify_statistics.py results/compact_outcomes.npz results MAIN_TEX       # needs numpy and scipy

`MAIN_TEX` is the manuscript source (`main.tex`), which is supplied with the submission and is not part of this repository. On the submitted manuscript the first script reports 425 passed, 0 failed and 3 not checked, and the second 656 passed and 0 failed. The outputs are in `docs/verification_outputs/`. Items that cannot be recomputed from the stored files are reported as NOT CHECKED rather than passed (`docs/VERIFICATION.md`).

## Tests and smoke run

    python tests/test_operators_gcc.py   # compile-and-run differential test of operators and normalizers
    python tests/test_smoke.py           # fixtures -> data prep -> bag-of-tokens run -> analysis on synthetic results
    python tests/test_chunking.py        # window splitting and max-over-windows scoring of the encoder

    python -m src.data.prepare --smoke --fixtures tests/fixtures
    bash scripts/run_all.sh --smoke

The smoke run uses tiny synthetic fixtures and Qwen2.5-Coder-0.5B. Its numbers mean nothing and go to `results_smoke/`. The fixtures never appear in reported results.

## Not included

- PrimeVul itself. It is downloaded by `scripts/prepare_data.sh` (see [Data](#data)).
- Trained model weights. No reported number depends on them: the per-pair predictions and scores, logs, seeds and configurations are included, and the follow-up retraining reproduced the stored predictions exactly.
- Pretrained models (CodeBERT, UniXcoder, Qwen2.5-Coder-7B-Instruct). They are downloaded from Hugging Face at the revisions pinned in `configs/revisions.lock.json`.
- flawfinder and cppcheck binaries. Install them as shown in [Setup](#setup).
- The manuscript source.

## Known limits

- Operators work on lexer tokens, not syntax trees. On PrimeVul, preservation is checked structurally only; none of the 870 chronological test functions compiles on its own. Behaviour is checked by compiling and running 11 self-contained C programs (286 variants, `tests/c_cases.py`).
- Encoders read the first 510 content tokens. The vulnerable and patched members have identical encoder input in 29% to 37% of test pairs, so pair-level success is impossible for those pairs.
- The bag-of-tokens L-BFGS fit stops at its iteration limit, so a refit depends on library versions and BLAS threading. With default threads in the pinned environment the refit matches the stored scores; with one thread it differs by up to 16.1 in score. See `results/PROVENANCE.md` and `results/audit_pinned_20261129/`.
- `failure_analysis.py` needs `transformers` and the model tokenizers. If a tokenizer cannot be loaded it falls back to a regex proxy and records `"tokenizer": "regex proxy"` in its output. The stored `results/failure/*.json` were produced with the model tokenizers.
- In `analyze.py`, the RQ3 recovery ratio is computed against the raw clean baseline. The paper uses the difference-in-differences against the normalized clean condition, which `verify_statistics.py` recomputes.
- Static analysers run on functions that usually need project headers; findings caused by missing includes are excluded by rule (`src/models/static_tools.py`).
- Qwen2.5-Coder may have seen public CVE code during pretraining. The zero-shot result is reported with that caveat.

## Licence and third-party material

The code is released under the MIT licence (`LICENSE`). PrimeVul is not redistributed here; the `colin/PrimeVul` mirror lists it under the MIT licence, and the function code in it keeps the licences of the original projects. Cite the PrimeVul paper (Ding et al., ICSE 2025) if you use it. The pretrained models are not redistributed; their licences are those on their model cards. flawfinder (GPL-2.0) and cppcheck (GPL-3.0) are used as external tools and are not redistributed.

## Citation

If you use this code, cite the paper and the repository.

    @misc{Alali2026vulnobf,
      author       = {Ananbeh, Obieda and Alali, Dafer},
      title        = {{vulnobf}: Replication package for a pair-level evaluation of vulnerability detectors under code obfuscation on {PrimeVul}},
      year         = {2026},
      howpublished = {GitHub repository, \url{https://github.com/oananbeh/vulnobf}},
      note         = {Version 1.0.0}
    }
