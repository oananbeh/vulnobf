# Added experiments and analyses (post hoc follow-ups, run after the original study)

Classification: everything below is a follow-up to the original study. The original analyses (`results/raw.tar.gz`, `results/pair_level_baselines.json` and related) are unchanged. Slurm jobs: 420262 (first attempt, 4 of 10 tasks finished), 420278 (re-run), 420279 (pilot).

## 1. New HPC experiments (run 2026-11-30)

Files: `results/added_experiments/` (`matched_encoders/`, `pilot30/`, `logs/`). Slurm jobs 420262 (first attempt, 4 of 10 tasks finished), 420278 (re-run of tasks 2, 3, 6-9), 420279 (pilot). Failures of the first attempt: home-directory disk quota exceeded (write errors, pilot launch failure) and a SIGPIPE in the sbatch script (tasks 6-9). No result was affected; the failed tasks were deleted and re-run from scratch.

### 1.A. Matched-edit control for CodeBERT and UniXcoder (chronological split, T0, 5 seeds each)
Completeness: `check_outputs.py matched` 259 checks, 0 failed. String-encoding negative control (identical texts in both builds): max score difference 0 in all 10 runs.

**Validity gate (pre-specified): passed, exactly.** The retrained models reproduce the stored runs bit for bit on the compared quantities: for every one of the 10 runs the clean predictions and scores equal the stored ones; the independent-edit pair-correct and ranking share agree with the stored operator conditions to 0.0000 (max absolute difference over six operators). Clean pair-correct / ranking share: CodeBERT 0.0552 / 0.5770 (stored 0.0552 / 0.5770); UniXcoder 0.0989 / 0.6106 (stored 0.0989 / 0.6106). Training is deterministic on this node and software stack, so the comparison below is on the original models, not a look-alike.

Seed-mean pair-correct and ranking share, independent (I) vs matched (M) edits of the same models; exact McNemar on majority-vote flags, Holm over the six operators within each encoder.

| encoder | operator | pair-correct I / M | ranking share I / M | b/c (I-only / M-only correct) | p raw | p Holm |
|---|---|---|---|---|---|---|
| CodeBERT | rename | 0.055 / 0.053 | 0.566 / 0.565 | 5/3 | 0.727 | 1.000 |
| | string enc. | 0.053 / 0.053 | 0.568 / 0.568 | 0/0 | 1.000 | 1.000 |
| | dead code | 0.057 / 0.047 | 0.588 / 0.573 | 9/3 | 0.146 | 0.730 |
| | opaque | 0.057 / 0.052 | 0.546 / 0.565 | 9/6 | 0.607 | 1.000 |
| | flatten | 0.057 / 0.053 | 0.572 / 0.576 | 4/1 | 0.375 | 1.000 |
| | all ops | 0.050 / 0.038 | 0.560 / 0.559 | 10/1 | 0.0117 | 0.070 |
| UniXcoder | rename | 0.105 / 0.091 | 0.596 / 0.597 | 9/10 | 1.000 | 1.000 |
| | string enc. | 0.099 / 0.099 | 0.616 / 0.616 | 0/0 | 1.000 | 1.000 |
| | dead code | 0.110 / 0.097 | 0.594 / 0.589 | 18/5 | 0.0106 | 0.064 |
| | opaque | 0.115 / 0.096 | 0.596 / 0.598 | 22/9 | 0.0294 | 0.147 |
| | flatten | 0.097 / 0.098 | 0.593 / 0.612 | 5/5 | 1.000 | 1.000 |
| | all ops | 0.103 / 0.093 | 0.570 / 0.581 | 11/13 | 0.839 | 1.000 |

**Pre-specified reading:** the manuscript's wording changes only if a matched-versus-independent difference is supported after Holm. None is (smallest adjusted p 0.064 for UniXcoder dead code, 0.070 for CodeBERT all operators). The result is a null with direction: in 10 of 12 comparisons independent edits give an equal or slightly higher pair-correct rate than matched edits (differences 0.000 to 0.019), the pattern the bag-of-tokens analysis showed for opaque predicates, but at a size the data cannot separate from zero (minimum detectable pair-correct difference about 0.02 to 0.03 for these encoders, see section 2 below). Ranking-share differences are 0.000 to 0.019. The encoders' pair-level effects in the paper therefore stand as reported; they cannot be attributed to unmatched edits, and they cannot be shown to be free of them either.

### 1.B. 30-epoch validation-only pilot (4 jobs; test split never read: `test_split_read` false, checker 87 checks passed)
Rule (fixed before running): full 30-epoch test run only if best validation AUC (mean of 2 seeds) exceeds the 10-epoch mean by >= 0.02 and the validation ranking share at the best epoch also exceeds the 10-epoch mean.
| encoder | 10-epoch AUC / rank | best AUC (seeds 0, 1) | gain | rank at best | met? |
|---|---|---|---|---|---|
| CodeBERT | 0.5328 / 0.5777 | 0.5345 (ep. 13), 0.5280 (ep. 28) = 0.5313 | -0.0015 | 0.587 | no |
| UniXcoder | 0.5730 / 0.6127 | 0.5905 (ep. 11), 0.5856 (ep. 30) = 0.5880 | +0.0150 | 0.606 | no (both conditions) |
CodeBERT: training loss stays at 0.693 through epoch 30 (constant predictor); final-epoch validation AUC 0.4996 and 0.4973. More epochs do not make it train. UniXcoder: validation AUC peaks around epoch 10 to 11 (0.582 and 0.581 at epoch 10), then plateaus or declines (0.564 final, seed 0) while training loss falls to 0.31 to 0.32: the 10-epoch choice sits near the best the 30-epoch schedule offers on validation, and further training fits the training set, not validation. The best-epoch values are maxima over 30 epochs and are optimistically biased; the rule used them anyway, so it was lenient toward more training.
**Decision:** no 30-epoch test run. The 10-epoch configuration and the current encoder wording stand. The pilot checkpoints (final and validation-best) are not part of the release, like the other weights; they were not used for any further analysis.

### 1.C. Environment (from `seed_*_env.json`)
Node type: 2 x 24-core Intel Xeon Platinum 8160 @ 2.10 GHz (48 CPUs, 1 thread/core), Tesla V100-PCIE-16GB, numpy built against OpenBLAS 0.3.23 (64-bit ints, DYNAMIC_ARCH), torch 2.4.1, `OMP_NUM_THREADS=8`, torch intra-op threads 8, `torch.use_deterministic_algorithms` False, cudnn deterministic True. Full lscpu, BLAS configuration (numpy `show_config`), package list, file hashes and Slurm variables are in each env JSON. This fills the previously unrecorded CPU model, BLAS and thread count for the encoder runs.

## 2. Added analyses on the stored results

Scripts: `scripts/recompute_length_baseline.py`, `scripts/cluster_and_sensitivity.py`, `scripts/matched_encoder_intervals.py`. Outputs: `results/length_baseline_recompute.json`, `results/pair_metadata.csv`, `results/added_analyses/cluster_and_sensitivity.{json,_output.txt}`, `results/added_experiments/matched_encoders/intervals.json`. Resampling seeds fixed (B = 10,000).

#### 2.21 Length baseline from raw PrimeVul
Pairs identified by the PrimeVul `idx` of both members; text and label read from the raw `colin/PrimeVul` files (revision 4fd71583). Raw text equals the processed clean text for all 905 pairs, labels agree. Independent tokeniser re-implementation.
| setting | pairs | pair-correct | ranking share | ties |
|---|---|---|---|---|
| chronological | 435 | 0.8023 | 0.8483 | 0.0920 |
| random | 470 | 0.8234 | 0.8617 | 0.0766 |
Identical to the paper. Other size measures give ranking share 0.805 to 0.876 (chronological: lines 0.805, words 0.830, characters 0.876; random: 0.813, 0.850, 0.871). The result does not depend on the token definition; characters are the strongest. Seven `idx` values occur in more than one raw split; they were resolved by text match.

### 2.2 Length rule against the detectors
Paired difference in ranking share (length minus detector), project-clustered bootstrap. Strongest detector chosen after the fact: bag-of-tokens in both settings (by ranking share). Selection handled by (a) an intersection-union test (p = largest one-sided p over the six detectors), (b) a CI for length minus the best detector recomputed inside every resample, (c) Holm over the six two-sided p values.
| | chronological | random |
|---|---|---|
| length minus bag-of-tokens | +0.091 [0.042, 0.128] | +0.151 [0.105, 0.197] |
| IUT one-sided p (length better than all six) | 0.0006 | 0.0001 (floor) |
| Holm, all six detectors | <= 0.0012 | <= 0.0006 |
Pair-correct: exact McNemar, length-only vs detector-only correct pairs, e.g. 306 / 1 against bag-of-tokens (chronological), 344 / 8 (random); p < 1e-89 for every detector.
The claim "a length rule ranks more pairs correctly than every detector" is statistically supported in both settings. It says nothing about whether any detector uses length.

### 2.3 Project clustering
143 (chronological) and 166 (random) projects, but effective clusters are 17.1 and 19.4 (1/sum of squared shares; tensorflow 72 pairs and linux 57 in the chronological test set, linux 93 in the random one). Design effects of the clean metrics are modest (0.9 to 1.7). Cluster intervals are slightly wider for UniXcoder, Qwen2.5-Coder and the length rule.
Operator effects, Holm within detector < 0.05:
| endpoint / test | chronological | random |
|---|---|---|
| pair-correct, exact McNemar (paper) | 1: bow string enc. | 4: bow string enc., Qwen dead code, Qwen all, cppcheck dead code |
| pair-correct, project sign-flip | 1 (same) | 2: bow string enc., Qwen dead code |
| ranking share, pair sign-flip | 5 | 4 |
| ranking share, project sign-flip | 5 (same set) | 4 (same set) |
Reading: the single chronological pair-correct effect and all ranking-share effects survive project clustering. Two random-split pair-correct effects (Qwen2.5-Coder all operators, cppcheck dead code) do not. The paper's "four on the random split" should be qualified.

### 2.4 Sensitivity (minimum detectable effect), 80% power, exact McNemar at the observed discordance rate (a nuisance parameter, not the effect)
Median over the six operators, alpha 0.05 (Holm-six alpha about 10 to 20% larger):
| detector | chronological | random |
|---|---|---|
| bag-of-tokens | 0.043 | 0.041 |
| CodeBERT | 0.021 | 0.022 |
| UniXcoder | 0.026 | 0.030 |
| Qwen2.5-Coder | 0.027 | 0.028 |
| flawfinder | not reachable | not reachable |
| cppcheck | not reachable | 0.019 |
Cluster adjustment (x sqrt of the design effect of each comparison) changes these by at most 0.003 at the median. Ranking-share MDEs (cluster-normal): 0.03 to 0.09 for the learned detectors and Qwen, about 0.01 or less for the static tools. "Not reachable": too few discordant pairs for any effect to reach 80% power.
Meaning: against clean pair-correct rates of 0.01 to 0.11, effects below roughly 2 to 4 points cannot be detected for the learned detectors, which is a 40% or larger relative loss for bag-of-tokens and 20 to 40% for the encoders. For the static analysers and for most Qwen comparisons the data cannot support "no effect". Largest pair-correct effects not excluded by a cluster 95% interval: 0.078 (bow string encoding, chronological), 0.092 (Qwen dead code, random).


## 3. How to rerun

The two code packages sit in the repository root: `matched_edit_encoders/` and `encoder_training_pilot/`. Requirements: the original environment (`requirements.txt` pins), the offline Hugging Face cache holding the snapshots in `configs/revisions.lock.json`, `data/processed/{train,valid,test}.jsonl` built by `bash scripts/prepare_data.sh` (7568 / 960 / 870 rows), one 16 GB GPU per task, about 25 GiB free disk. Set `--partition` in the three `.sbatch` files. Use the original configs unchanged (`grad_accum` 1).

1. Smoke test first: `sbatch matched_edit_encoders/smoke_test.sbatch` (passes when the log ends with `SMOKE TEST PASSED`; outputs only to `*/out_smoke/`, never analysed).
2. `sbatch matched_edit_encoders/run_matched.sbatch` (array 0-9: CodeBERT seeds 0-4, UniXcoder seeds 0-4) and `sbatch encoder_training_pilot/run_pilot30.sbatch` (array 0-3: validation only).
3. Checks: `python matched_edit_encoders/check_outputs.py matched --out matched_edit_encoders/out --ckpt matched_edit_encoders/ckpt` and `python matched_edit_encoders/check_outputs.py pilot --out encoder_training_pilot/out --ckpt encoder_training_pilot/ckpt_pilot`.
4. Analysis: `python matched_edit_encoders/analyze_matched.py matched_edit_encoders/out --stored-raw <extracted results/raw> --json <out>/analysis.json`; `python encoder_training_pilot/analyze_pilot.py encoder_training_pilot/out --json <out>/decision.json`; `python scripts/matched_encoder_intervals.py` for the intervals.

Weights, per-epoch validation-best state (selected by validation AUC only), validation predictions and environment metadata are saved by read-only observers around the unmodified `train_predict` (`ckpt_capture.py`). They do not alter training. The pilot never opens the test split.

The 14 October partial run used `grad_accum: 4` and must not be mixed with these settings (`results/partial_run_20261014/README.md`).
