# Training-length pilot for the encoders (validation only)

Status: **run (2026-11-30); the decision rule was not met and no test-split run followed. Results: `results/added_experiments/pilot30/`, summary in `docs/ADDED_EXPERIMENTS.md`.** Use `run_pilot_ckpt.py` (saves weights, validation predictions, environment; never opens the test split) and `analyze_pilot.py` (applies the rule below). Instructions: `docs/ADDED_EXPERIMENTS.md`. Clarification fixed before running: "ranking share rises" = mean validation ranking share at the best-AUC epoch exceeds the 10-epoch mean (CodeBERT 0.5777, UniXcoder 0.6127). Purpose: test whether the "lightly trained" limitation of the encoder results is a matter of training length. Uses the existing `--pilot` mode of `scripts/run_one.py`: trains, logs per-epoch validation AUC, ranking share and accuracy, never scores the test split. Nothing under `results/` is touched.

Run from the repository root: `sbatch encoder_training_pilot/run_pilot30.sbatch` (4 tasks). Output: `encoder_training_pilot/out/raw/<condition>/seed_<k>_pilot.json` (`history` per epoch, `valid_clean`).

Pre-specified decision rule (fixed before any run), using only validation data:
- Compare, per encoder, the best validation AUC over the 30 epochs (mean of the two seeds) with the mean final-epoch validation AUC of the five 10-epoch seeds (CodeBERT 0.533, UniXcoder 0.573 on the chronological split).
- A full 30-epoch run on the test split is warranted only if the gain is at least 0.02 AUC and the validation ranking share rises too. Otherwise the report is: more epochs do not change the validation signal, and the 10-epoch results stand as a stable, lightly trained configuration.
- If the training loss falls below 0.3 while validation AUC falls, the model memorizes; that is reported as overfitting, not as a better detector.
- The epoch used for any later test run is the validation-best epoch, fixed in writing before the test split is touched.
