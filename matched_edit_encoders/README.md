# Matched-edit control for CodeBERT and UniXcoder (chronological split, T0)

Status: **run and analysed (2026-11-30); results in `results/added_experiments/matched_encoders/`, summary in `docs/ADDED_EXPERIMENTS.md`.** Run order, expected outputs and the completion checklist are in `docs/ADDED_EXPERIMENTS.md` (section 3); run `smoke_test.sbatch` first. Weights, validation predictions and environment metadata are saved by `ckpt_capture.py`. Nothing here modifies the original `results/raw.tar.gz`, the code of the original runs or the stored analyses.

## Why the stored checkpoints cannot be used
`src/models/encoder.py::train_predict` deletes the model after scoring and no code path writes weights (`grep -rn "save_pretrained\|torch.save"` finds nothing). No fine-tuned encoder checkpoint existed for the original runs. The experiment therefore **retrains** each encoder with the original config (`configs/codebert__T0__v2.yaml`, `configs/unixcoder__T0__v2.yaml`: ten epochs, lr 2e-5, batch 16, seeds 0–4, last-epoch model, no checkpoint selection) using the unmodified training function, and scores in the same process and with the same model:

| condition | text |
|---|---|
| `clean` | clean test functions |
| `indep:<op>` | stored obfuscated test texts (independent edits for the two members), the six conditions rename, strenc, deadcode, opaque, flatten, allops |
| `matched:<op>` | same operators, both members of a pair edited with one key `f"{pair_id}|matched|{idx of the vulnerable member}"` (identical to `scripts/sensitivity_bow.py`; plumbing test confirmed identical key construction) |

Comparing matched with independent edits **within the same retrained models** is the primary analysis; it does not depend on the retrain reproducing the stored run. The retrain was expected to be a replicate (GPU kernels are not guaranteed bit-deterministic); in the event it reproduced the stored clean predictions and scores exactly (validity gate passed). `analyze_matched.py` reports the replicate's clean metrics next to the stored ones (`--stored-raw`).

## Run (HPC)
1. From the repository root, with the original environment and prepared data (`bash scripts/prepare_data.sh` → `data/processed/{train,valid,test}.jsonl`) and the model snapshots from `configs/revisions.lock.json` in the offline HF cache:
   ```
   sbatch matched_edit_encoders/run_matched.sbatch   # edit --partition first; 10 array tasks, 1 GPU each, ~25 min per task
   ```
2. Quick check before submitting everything: `sbatch --array=0 ...` (CodeBERT seed 0), then confirm `matched_edit_encoders/out/codebert__T0__v2/seed_0_matched.json` exists, `history[-1].train_loss` is near 0.68 (the stored seed 0 ended at 0.680) and the log shows ten epochs.
3. Analyse (stdlib only):
   ```
   python matched_edit_encoders/analyze_matched.py matched_edit_encoders/out --stored-raw results/raw --json matched_edit_encoders/out/analysis.json
   ```
   (`results/raw.tar.gz` must be extracted for `--stored-raw`; use a scratch copy, do not extract over `results/`.)
4. Outputs: `matched_edit_encoders/out/` (JSON, JSONL and logs) and the `matched_*.log` files. The stored outputs of the run reported in the paper are in `results/added_experiments/matched_encoders/`.

## Pre-specified reading of the results (fixed before any run)
- Endpoints: pair-correct and ranking share (ties 0.5), seed means; pair-level exact McNemar on majority-vote flags, matched versus independent, Holm over the six operators within each encoder.
- Validity gate: if the replicate's clean pair-correct or ranking share differs from the stored five-seed mean by more than the stored seed standard deviation (CodeBERT 0.050 / 0.048, UniXcoder 0.006 / 0.017 for pair-correct / ranking share) the run is reported as a different training outcome and the comparison to stored independent values is not used; the within-run matched-versus-independent contrast is still reported.
- The manuscript's wording on the encoders changes only if a matched-versus-independent difference is supported after Holm correction. A null result is reported as a null result with its resolution (CodeBERT's clean signal is near the floor, so power is low).
- Not covered: Qwen2.5-Coder, flawfinder, cppcheck (no training; matched edits could be scored without retraining and are listed as a possible follow-up), the random split.
