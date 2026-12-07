"""Matched-edit evaluation for the fine-tuned encoders (CodeBERT, UniXcoder), chronological split.

Why this retrains: the release code (src/models/encoder.py) deletes the model after scoring and no checkpoint was
written, so no trained weights exist. This script therefore retrains with the SAME config, seed and training
function (src.models.encoder.train_predict, unmodified) and scores, in the same process and with the same model:
  clean, the five operators and the composition with the original independent edits (the stored test texts), and
  the same six conditions with matched edits (both members of a pair share one key, exactly as in scripts/sensitivity_bow.py:
  key = f"{pair_id}|matched|{idx of the vulnerable member}").
Training texts, hyperparameters, selection (none: last epoch), seeds and split are those of results/raw/<condition>.

Usage (from the repository root, after scripts/prepare_data.sh):
  python matched_edit_encoders/run_matched_encoder.py --config configs/codebert__T0__v2.yaml --seed 0 --out matched_edit_encoders/out
  (--smoke: 2 epochs, 64 training pairs, 40 test pairs, writes under --out which must contain "smoke"; a plumbing test, not a result)
Writes, per run: out/<condition>/seed_<n>_matched.json, _matched_predictions.jsonl, _valid_predictions.jsonl, _env.json, _matched.log,
and the trained weights under <ckpt>/<condition>/seed_<n>/ (final/ = last epoch, best_val/ = validation-AUC-best epoch if different).
Nothing under results/ is touched. The weights are captured around the unmodified train_predict (see ckpt_capture.py)."""
import argparse, json, os, sys, time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from src.eval.metrics import compute_metrics
from src.obf.operators import apply_op
from src.utils.common import OPS, hardware, load_config, package_versions, read_jsonl, revisions, seed_everything, config_hash
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ckpt_capture import Capture, write_env

CONDS = OPS + ["allops"]


def build_matched(test):
    vidx = {r["pair_id"]: r["idx"] for r in test if r["role"] == "vuln"}
    return {f"matched:{op}": [apply_op(r["text"]["clean"], op, f"{r['pair_id']}|matched|{vidx[r['pair_id']]}") for r in test]
            for op in CONDS}


def main(train_predict=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default=None)
    ap.add_argument("--ckpt", default=None, help="checkpoint root (default: <out>/../ckpt, or <out>/ckpt for --smoke)")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--force", action="store_true", help="overwrite existing outputs of this condition and seed")
    a = ap.parse_args()
    cfg = load_config(a.config)
    if a.smoke:
        assert "smoke" in os.path.basename(os.path.normpath(a.out)), "--smoke requires an --out directory whose name contains 'smoke'"
        cfg["encoder"].update({"epochs": 2, "train_limit_pairs": 64})
    else:
        assert "smoke" not in a.out, "output directory name contains 'smoke' but --smoke was not given"
    assert cfg["detector"] == "encoder" and cfg["regime"] == "T0" and not cfg["train_ops"], "T0 encoder configs only"
    assert "processed_random" not in cfg["data"]["processed_dir"], "chronological split only (as for the bag-of-tokens sensitivity)"
    injected = train_predict is not None   # only the plumbing test injects a stub trainer
    if train_predict is None:
        from src.models.encoder import train_predict
    try:
        import torch
        device = a.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    except ImportError:  # only reachable in the plumbing test with a stub trainer
        device = a.device or "cpu"
    pdir = os.path.join(ROOT, cfg["data"]["processed_dir"])
    train, valid, test = (read_jsonl(os.path.join(pdir, f"{s}.jsonl")) for s in ("train", "valid", "test"))
    if a.smoke:  # rows are stored vulnerable, patched, vulnerable, patched, ...; keep whole pairs
        test, valid = test[:80], valid[:80]
        assert all(test[i]["pair_id"] == test[i + 1]["pair_id"] for i in range(0, len(test), 2))
    name = cfg["condition"]
    ckpt_root = a.ckpt or (os.path.join(a.out, "ckpt") if a.smoke else os.path.join(os.path.dirname(os.path.abspath(a.out)), "ckpt"))
    ckpt_dir = os.path.join(ckpt_root, name, f"seed_{a.seed}")
    done = os.path.join(a.out, name, f"seed_{a.seed}_matched.json")
    if os.path.exists(done) and not a.force:
        print(f"SKIP: {done} exists (use --force to overwrite)"); return
    os.makedirs(os.path.join(a.out, name), exist_ok=True)
    logf = open(os.path.join(a.out, name, f"seed_{a.seed}_matched.log"), "a")

    def log(m):
        line = f"[{time.strftime('%H:%M:%S')}] {name} seed={a.seed}: {m}"
        print(line, flush=True); logf.write(line + "\n"); logf.flush()

    seed_everything(a.seed)
    revs = revisions()
    mid = cfg["model_id"]
    test_texts = {"clean": [r["text"]["clean"] for r in test]}
    test_texts.update({f"indep:{c}": [r["text"][c] for r in test] for c in CONDS})
    test_texts.update(build_matched(test))
    hash_files = [a.config, "configs/base.yaml", "src/models/encoder.py", "src/obf/operators.py", "src/utils/common.py",
                  "src/eval/metrics.py", "results/revisions.lock.json", "matched_edit_encoders/run_matched_encoder.py",
                  "matched_edit_encoders/ckpt_capture.py"] + [os.path.join(cfg["data"]["processed_dir"], f"{s}.jsonl") for s in ("train", "valid", "test")]
    write_env(os.path.join(a.out, name, f"seed_{a.seed}_env.json"), ROOT, {"seed": a.seed, "smoke": a.smoke, "config_hash": config_hash(cfg),
              "determinism_note": "seed_everything sets cudnn.deterministic only; fp16 autocast; scatter_reduce is not bit-deterministic"},
              hash_files)
    t0 = time.time()
    if injected:
        preds, trunc, valid_out, history = train_predict(cfg, train, valid, test_texts, a.seed, device, mid,
                                                         revs.get(f"model:{mid}"), cfg["train_ops"], log)
        ckmeta = {"auc_calls_consistent": None, "note": "stub trainer, no checkpoint"}
    else:
        cap = Capture(cfg["encoder"]["epochs"])
        with cap.active():
            preds, trunc, valid_out, history = train_predict(cfg, train, valid, test_texts, a.seed, device, mid,
                                                             revs.get(f"model:{mid}"), cfg["train_ops"], log)
        ckmeta = cap.save(ckpt_dir)
    log(f"checkpoints written to {ckpt_dir}: best-validation epoch {ckmeta.get('best_valid_auc_epoch')} (AUC {ckmeta.get('best_valid_auc')}), "
        f"auc calls consistent={ckmeta['auc_calls_consistent']}")
    tgt, pids, roles = [r["target"] for r in test], [r["pair_id"] for r in test], [r["role"] for r in test]
    metrics, rows = {}, []
    for c, (p, s) in preds.items():
        metrics[c] = compute_metrics(tgt, [int(x) for x in p], [float(x) for x in s], pids, roles)
        rows += [{"cond": c, "pair_id": r["pair_id"], "role": r["role"], "target": r["target"], "pred": int(p[i]),
                  "score": round(float(s[i]), 6)} for i, r in enumerate(test)]
    json.dump({"condition": name, "seed": a.seed, "config_hash": config_hash(cfg), "config": cfg,
               "model_revision": revs.get(f"model:{mid}"), "package_versions": package_versions(), "hardware": hardware(),
               "wall_time_sec": round(time.time() - t0, 1), "history": history, "truncation_share": trunc,
               "checkpoint": {"dir": ckpt_dir, **ckmeta}, "smoke": a.smoke, "n_test_pairs": len(test) // 2,
               "metrics": metrics, "note": "retrain replicate; scores are sigmoid(logit_vuln-logit_benign), as in results/raw"},
              open(os.path.join(a.out, name, f"seed_{a.seed}_matched.json"), "w"), indent=1)
    with open(os.path.join(a.out, name, f"seed_{a.seed}_matched_predictions.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    if valid_out is not None:
        with open(os.path.join(a.out, name, f"seed_{a.seed}_valid_predictions.jsonl"), "w") as f:
            for i, r in enumerate(valid):
                f.write(json.dumps({"pair_id": r["pair_id"], "role": r["role"], "target": r["target"],
                                    "pred": int(valid_out[0][i]), "score": round(float(valid_out[1][i]), 6)}) + "\n")
    log("done")


if __name__ == "__main__":
    main()
