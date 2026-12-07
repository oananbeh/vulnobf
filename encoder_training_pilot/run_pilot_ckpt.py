"""Validation-only training-length pilot with checkpoint, validation-prediction and environment capture.
Same call as `scripts/run_one.py --pilot` (train_predict with skip_test=True), plus ckpt_capture. The test split file is never opened.
Usage (repository root): python encoder_training_pilot/run_pilot_ckpt.py --config encoder_training_pilot/codebert__T0__pilot30.yaml --seed 0 --out encoder_training_pilot/out
  --smoke: 2 epochs, 64 training pairs, 40 validation pairs; --out must contain "smoke".
Writes out/raw/<cond>/seed_<k>_pilot.json (same keys as run_one --pilot, plus checkpoint metadata), seed_<k>_valid_predictions.jsonl,
seed_<k>_env.json, log; weights under <ckpt>/<cond>/seed_<k>/ (final/ and best_val/)."""
import argparse, json, os, sys, time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "matched_edit_encoders"))
from src.eval.metrics import compute_metrics
from src.utils.common import config_hash, load_config, read_jsonl, revisions, seed_everything
from ckpt_capture import Capture, write_env


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True); ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--ckpt", default=None)
    ap.add_argument("--device", default=None); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    cfg = load_config(a.config)
    assert cfg["detector"] == "encoder" and cfg["regime"] == "T0" and not cfg["train_ops"]
    assert cfg["encoder"].get("eval_each_epoch"), "the pilot needs per-epoch validation"
    if a.smoke:
        assert "smoke" in os.path.basename(os.path.normpath(a.out))
        cfg["encoder"].update({"epochs": 2, "train_limit_pairs": 64})
    else:
        assert "smoke" not in a.out
    import torch
    device = a.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    pdir = os.path.join(ROOT, cfg["data"]["processed_dir"])
    train, valid = (read_jsonl(os.path.join(pdir, f"{s}.jsonl")) for s in ("train", "valid"))   # test.jsonl is deliberately not read
    if a.smoke:
        valid = valid[:80]
    name = cfg["condition"]
    odir = os.path.join(a.out, "raw", name)
    ckpt_root = a.ckpt or (os.path.join(a.out, "ckpt") if a.smoke else os.path.join(os.path.dirname(os.path.abspath(a.out)), "ckpt_pilot"))
    ckpt_dir = os.path.join(ckpt_root, name, f"seed_{a.seed}")
    done = os.path.join(odir, f"seed_{a.seed}_pilot.json")
    if os.path.exists(done) and not a.force:
        print(f"SKIP: {done} exists (use --force)"); return
    os.makedirs(odir, exist_ok=True)
    logf = open(os.path.join(odir, f"seed_{a.seed}_pilot.log"), "a")

    def log(m):
        line = f"[{time.strftime('%H:%M:%S')}] {name} seed={a.seed}: {m}"
        print(line, flush=True); logf.write(line + "\n"); logf.flush()

    seed_everything(a.seed)
    revs = revisions(); mid = cfg["model_id"]
    write_env(os.path.join(odir, f"seed_{a.seed}_env.json"), ROOT,
              {"seed": a.seed, "smoke": a.smoke, "config_hash": config_hash(cfg), "test_split_read": False},
              [a.config, "configs/base.yaml", "src/models/encoder.py", "src/utils/common.py", "src/eval/metrics.py",
               "results/revisions.lock.json", "encoder_training_pilot/run_pilot_ckpt.py", "matched_edit_encoders/ckpt_capture.py",
               os.path.join(cfg["data"]["processed_dir"], "train.jsonl"), os.path.join(cfg["data"]["processed_dir"], "valid.jsonl")])
    from src.models.encoder import train_predict
    t0 = time.time()
    cap = Capture(cfg["encoder"]["epochs"])
    with cap.active():
        _, _, valid_out, history = train_predict(cfg, train, valid, {}, a.seed, device, mid, revs.get(f"model:{mid}"),
                                                 cfg["train_ops"], log, skip_test=True)
    ck = cap.save(ckpt_dir)
    vy = [r["target"] for r in valid]
    vm = compute_metrics(vy, [int(x) for x in valid_out[0]], [float(x) for x in valid_out[1]],
                         [r["pair_id"] for r in valid], [r["role"] for r in valid])
    with open(os.path.join(odir, f"seed_{a.seed}_valid_predictions.jsonl"), "w") as f:
        for i, r in enumerate(valid):
            f.write(json.dumps({"pair_id": r["pair_id"], "role": r["role"], "target": r["target"],
                                "pred": int(valid_out[0][i]), "score": round(float(valid_out[1][i]), 6)}) + "\n")
    json.dump({"condition": name, "seed": a.seed, "config": cfg, "config_hash": config_hash(cfg), "history": history,
               "valid_clean": vm, "wall_time_sec": round(time.time() - t0, 2), "smoke": a.smoke, "test_split_read": False,
               "checkpoint": {"dir": ckpt_dir, **ck}}, open(done, "w"), indent=1)
    log(f"pilot done: final valid AUC={vm['auc']:.3f}; best-validation epoch {ck.get('best_valid_auc_epoch')} (AUC {ck.get('best_valid_auc')})")


if __name__ == "__main__":
    main()
