# Pinned-environment audit: report

Run: `audit_pinned_20261129_184144` (Slurm job 419968), copied to the release as `results/audit_pinned_20261129/`. Nothing in the paper, code, or original results was changed.

## Environment
- Python 3.11.13, Linux 4.18 (el8), glibc 2.28, 8 CPUs / 32 GB, no GPU used.
- numpy 1.26.4, scipy 1.14.1, scikit-learn 1.5.2, pandas 2.2.2, transformers 4.44.2, tokenizers 0.19.1, huggingface_hub 0.24.6, torch 2.4.1+cu121 (all match the pins; preflight OK).
- HF_HUB_OFFLINE=1. Tokenizers loaded from pinned snapshots:
  - microsoft/codebert-base @ 3b0952feddeffad0063f274080e3c23d75e7eb39 (RobertaTokenizerFast, vocab 50265, vocab sha256[:16] d414d3302369632c)
  - microsoft/unixcoder-base @ 5604afdc964f6c53782a6813140ade5216b99006 (RobertaTokenizerFast, vocab 51416, vocab sha256[:16] 471111d35f0ee1f7)
- Deviation from the original environment: `refs/main` files were created by hand in the HF cache for both models, pointing at the pinned commits (needed because failure_analysis.py loads tokenizers by bare repo name). No other change.
- Self-check passed: all four failure runs report tokenizer = "model".
- Commands: `python audit/preflight.py`, then `sbatch audit/run_audit.sbatch` (failure_analysis.py for chrono and random; independent_window_check.py; sensitivity_bow.py with default threads and with OMP/OPENBLAS/MKL=1).

## Results vs stored outputs and paper

### Reproduced exactly
- All six CodeBERT window statistics (both splits): median changed tokens 21.0 / 21.5, p90 96.6 / 120.2, share <=5 tokens 0.154 / 0.138, identical in window 0.372 / 0.347, first diff beyond 510 same values. Stored = new = paper (37.2%, 34.7%, 162/435, 163/470).
- Detector blocks (pair outcomes, identical-score shares, AUC by length tercile) for bow, CodeBERT, UniXcoder: identical to stored.
- 'independent' columns of the sensitivity table (stored-score edits) and clean stored row (320 wins, 19 ties, 96 losses, 0.757, 44 pairs).
- Length share, project overlap, length-only AUC, pair-gap-equals-edit-tokens (1.0).

### Differs from stored; paper needs a decision
1. UniXcoder window (stored values came from the regex proxy, not the model tokenizer).
   - Model tokens, first diff beyond 510: 30.3% chrono (132/435), 29.4% random (138/470). Identical window = identical-score share (0.303 / 0.294), now consistent with the paper's own score statistic.
   - Paper says 20.9% / 19.1% and "21% to 37%". Those are regex-proxy values and do not match the stated method (510 subword tokens). With model tokens the range is 29% to 37%.
   - The regex proxy also gives 20.9% / 19.1% for CodeBERT, against 37.2% / 34.7% with the model tokenizer.
2. 96.5% identifier share: random split 0.965 reproduced; chrono gives 0.9625 (96.3%). The paper does not say which split.
3. Bag-of-tokens refit statistics (failure_analysis.py), both splits: top-token weights are about 20-35% smaller in magnitude and the order differs (top-25 overlap with stored 21-24 of 25); median |gap| 0.540 -> 0.433 (chrono), 0.451 -> 0.310 (random); share gap positive 0.717 -> 0.736 (chrono), 0.700 -> 0.696 (random). The new 0.736 and 0.696 equal the paper's 73.6% / 69.6% (320/435, 327/470), which the paper attributes to the stored scores. Named tokens in the paper missing from the new top-25: chrono g_ntohl (vulnerable), Exiv2 and OP_REQUIRES (benign); random ConstrainColormapIndex, some, Exiv2, crbug, SIZE_MAX. They may still be in the top 400; only 25 are stored.
4. Matched-edit and ablation table (default threads). Paper -> new:
   - clean refit: 317 wins, ranking 0.751, max score diff 24.6 -> 320 wins, 0.757, max diff 5e-7 (refit reproduces the stored scores)
   - matched pair-correct / ranking: rename 0.110/0.748 -> 0.110/0.755; string enc 0.064/0.679 -> 0.048/0.663; dead code 0.085/0.762 -> 0.080/0.764; opaque 0.094/0.682 -> 0.094/0.684; flatten 0.106/0.751 -> 0.101/0.757; composition 0.069/0.636 -> 0.055/0.608
   - ablations ranking / pair-correct: comments+whitespace 0.740/0.097 -> 0.752/0.083; N1 0.708/0.120 -> 0.697/0.113; keywords only 0.670/0.085 -> 0.661/0.074
   - Consequence for text: the refit noise argument (24.6; 0.016 and 0.006 gaps for string encoding and flattening) does not hold here: string encoding and flattening match stored exactly. String-encoding loss is 0.094 (0.757 -> 0.663). Opaque: matched 0.684 recovers about 0.10 of the 0.175 loss (about 58%). Composition: 0.608 recovers about 0.076 of 0.225 (about a third), not "half or more". Dead code still disappears.
5. Thread dependence: the 1-thread run gives different refit scores (max diff 16.1; clean 318 wins, 0.7529; pair-correct 45). L-BFGS stops at the iteration limit, so results depend on BLAS threading. The default-thread run is the one that reproduces the stored scores.

### Not run
- sensitivity_bow.py on the random split (script reads chronological scores only; needs a code change).
- Matched-edit runs for encoders, Qwen, static tools.
- Why the stored failure JSON and the paper's refit numbers differ from this run: the original thread count and CPU are not recorded. I cannot determine the cause.

Files: `results/audit_pinned_20261129/`
