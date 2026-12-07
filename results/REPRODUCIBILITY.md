# Reproducibility record

What is recorded, what is not, and what a rerun can and cannot reproduce. Sources: the per-run `results/raw/*/seed_*.json` (`hardware`, `package_versions`, `config_hash`, `wall_time_sec`), `results/environment_snapshot.txt`, `results/tool_versions.txt`, `slurm/*.sbatch`, and `results/audit_pinned_20261129/`. Nothing below was measured anew except where stated.

## Software
| Item | Value | Source |
|---|---|---|
| Python | 3.11.13 | environment snapshot, audit preflight |
| numpy / scipy / scikit-learn | 1.26.4 / 1.14.1 / 1.5.2 | recorded in every seed JSON and in the audit |
| transformers / tokenizers / huggingface_hub | 4.44.2 / 0.19.1 / 0.24.6 | audit preflight (tokenizers, hub); seed JSON (transformers) |
| torch | 2.4.1 (+cu121 in the audit) | seed JSON |
| flawfinder / cppcheck | 2.0.20 / 2.18.1 | `results/tool_versions.txt` (copied from the Slurm log; not stored in the result files) |
| Model revisions | CodeBERT `3b0952fe…`, UniXcoder `5604afdc…` (and the Qwen revision in `configs/revisions.lock.json`) | seed JSON, lock file |
All 290 seed files agree on these versions.

## Hardware
- Encoder, bag-of-tokens and Qwen runs: node reporting 48 CPUs; encoders on Tesla V100-PCIE-16GB (the job allocation showed four on a node; encoder seed files list four devices, one Qwen file lists one). 285 seed files report the four-GPU node, one reports one GPU.
- Static analysers: node reporting 40 CPUs, no GPU (four seed files: flawfinder and cppcheck, both splits).
- CPU model, microarchitecture, BLAS library and its version: **not recorded** for the original runs. The only CPU field stored is `os.cpu_count()`.
- Audit (job 419968): 8 CPUs allocated, 32 GB, no GPU, Linux 4.18 (el8), glibc 2.28. Default BLAS threading; the actual thread count and `numpy.show_config()` output were **not captured**. The pip wheels of numpy 1.26.4 bundle OpenBLAS (general property of the wheels, not read from the logs).

## Threading
- Slurm shard scripts (`slurm/run_shard.sbatch`, `pilot.sbatch`) set `OMP_NUM_THREADS=8`. The environment of the individual original bag-of-tokens jobs was not logged; whether that variable applied to them depends on how they were launched.
- Audit, default run: no thread variables set, 8 CPUs allocated. Audit, one-thread run: `OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=MKL_NUM_THREADS=1`.

## Seeds
- Training and evaluation seeds 0–4 for encoders (five seeds); deterministic detectors (bag-of-tokens, Qwen2.5-Coder scoring, flawfinder, cppcheck) run once (seed 0). Obfuscation operators: base seed 0, per-sample key derived from `(operator, pair_id, role, row index)`; matched-edit key `"{pair_id}|matched|{idx of the vulnerable member}"`.
- `seed_everything` sets Python, numpy and torch seeds, `cudnn.deterministic=True`, `cudnn.benchmark=False`. It does **not** call `torch.use_deterministic_algorithms`, and training uses fp16 autocast and `scatter_reduce`. A retrain with the same seed is therefore not guaranteed to be bit-identical, and none of the encoder checkpoints was saved.
- Bootstrap intervals: numpy `default_rng(0)`, 10,000 resamples (`src/eval/stats.py`; reproduced exactly by `scripts/verify_statistics.py`).

## Convergence
- Bag-of-tokens (L-BFGS, `max_iter=2000`): stops at the iteration limit. Both audit runs print `STOP: TOTAL NO. of ITERATIONS REACHED LIMIT` and the scikit-learn `ConvergenceWarning`. The original run logs contain no warning text (they hold only the one-line summary), so the original convergence status is **not recorded**; it is assumed to be the same because the configuration is unchanged. Consequence: refits depend on BLAS threading and hardware. Default-thread refit reproduces the stored scores to 5e-7; one thread differs by up to 16.1.
- Encoders: ten epochs, last-epoch model, no checkpoint selection. Training loss is still falling at epoch ten (Table `tab:curve`); CodeBERT stays near ln 2. They did not converge.
- Qwen2.5-Coder and the static tools involve no iterative fitting.

## Remaining limitations
1. The original runs saved no encoder checkpoints. The follow-up retrain (matched-edit experiment, chronological split, T0, five seeds per encoder) reproduced the original predictions exactly and its weights are not part of the release; checkpoints of the other regimes (Tall, leave-one-operator-out) and of the random split do not exist.
2. CPU model, BLAS library and thread count of the original runs and of the audit are unknown.
3. Original-run convergence warnings were not captured.
4. flawfinder and cppcheck versions are documented in a copied log, not in the result files.
5. The pinned-environment run needed hand-made `refs/main` pointers in the Hugging Face cache (see `PROVENANCE.md`).
6. The ranking-share p values, RQ2 and RQ3 pair-level tests of the paper were not produced by a script in the release (the release `scripts/analyze.py` computes the RQ2/RQ3 McNemar tests at function level, and writes only ranking-share means). `scripts/verify_statistics.py` recomputes them; its recomputed values agree with the manuscript except for rounding and the three Monte-Carlo-limited ranking p values corrected in the manuscript (see `docs/VERIFICATION.md`).


## Addendum 2026-11-30: environment of the new encoder runs (matched-edit retrain and 30-epoch pilot)
Recorded by `matched_edit_encoders/ckpt_capture.py` in each `seed_*_env.json` (`results/added_experiments/`): CPU Intel Xeon Platinum 8160 @ 2.10 GHz, 2 x 24 cores, 48 CPUs, 1 thread per core; GPU Tesla V100-PCIE-16GB; torch 2.4.1+cu121, numpy 1.26.4 with OpenBLAS 0.3.23 (64-bit integers, DYNAMIC_ARCH); `OMP_NUM_THREADS=8`, torch intra-op threads 8; `torch.use_deterministic_algorithms` False; cudnn deterministic True. Result: retraining with the stored seeds reproduced all 10 stored encoder runs exactly (clean predictions and scores identical), so the earlier statement that GPU kernels are not bit-deterministic did not cause any observable difference on this node. This holds for this software stack and node type only. The original encoder jobs' own CPU and BLAS settings remain unrecorded.
