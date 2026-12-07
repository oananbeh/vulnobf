# Partial matched-edit run of 14 October 2026 (incomplete; not used in any reported analysis)

**Status: incomplete and excluded.** This was an earlier attempt at a matched-edit control. It was stopped before finishing and it was not analysed, reported or used for any claim in the manuscript. It is kept only so that its existence and configuration are on record. Do not read it as a completed experiment.

## What it was
- Twelve configurations `configs/*__matched.yaml` and `*__matched__rnd.yaml`, using a matched-edit test file `test_matched.jsonl` built by `code/build_matched.py` (80 MB, regenerable; sha256 in `test_matched.jsonl.sha256`).
- Encoder configurations used `grad_accum: 4` (batch 16, so an effective batch of 64), unlike the original v2 runs and the later matched-edit retrain (`grad_accum: 1`). Training results are therefore not comparable with either.
- `code/run_one.diff` shows the one-line change to `run_one.py` that read `data.test_split` from the config. The released `run_one.py` does not have it.

## What exists
`raw_partial_matched.tar.gz` (sha256 in `raw_partial_matched.tar.gz.sha256`) holds the JSON and prediction files that were written:
| detector | files present |
|---|---|
| CodeBERT, chronological | seeds 1, 2, 3 |
| CodeBERT, random | seeds 0, 1, 2, 4 |
| UniXcoder | partial seeds on both splits |
| bag-of-tokens, flawfinder, cppcheck | seed 0, both splits |
| Qwen2.5-Coder | no output |
The remaining encoder seeds failed with offline model-cache errors.

## Why it is excluded
- Incomplete seed coverage, so no five-seed means.
- No independent-edit scores from the same trained models, so it cannot support a within-model matched-versus-independent contrast.
- The effective batch size differs from the protocol.
- Its matched-condition results were never inspected before the pre-specified retrain (`results/added_experiments/matched_encoders/`) was run and analysed, so that analysis is not shaped by it.
