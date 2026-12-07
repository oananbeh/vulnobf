"""Run one condition with one seed. Writes results/raw/<condition>/seed_<n>.json and seed_<n>_predictions.jsonl.
Usage: python scripts/run_one.py --config configs/codebert__T0.yaml --seed 0 [--smoke] [--device cuda:0]"""
import argparse
import json
import os
import sys
import time
import traceback

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.eval.metrics import compute_metrics
from src.utils.common import (ALL_EVAL_CONDS, ROOT, TEST_CONDS, Timer, config_hash, deep_merge, hardware, load_config,
                              package_versions, read_jsonl, revisions, seed_everything, write_jsonl)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--device", default=None)
    ap.add_argument("--results-dir", default=None)
    ap.add_argument("--pilot", action="store_true",
                    help="validation only: train, log per-epoch validation metrics, never score the test split")
    a = ap.parse_args()

    cfg = load_config(a.config)
    if a.smoke:
        cfg = deep_merge(cfg, cfg.get("smoke_overrides", {}))
    name = cfg["condition"]
    res_dir = a.results_dir or os.path.join(ROOT, "results_smoke" if a.smoke else "results")
    out_dir = os.path.join(res_dir, "raw", name)
    log_dir = os.path.join(res_dir, "logs")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, f"{name}__seed_{a.seed}.log")
    logf = open(log_path, "a")

    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {name} seed={a.seed}: {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    try:
        seed_everything(a.seed)
        try:
            import torch
            device = a.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        except ImportError:
            device = "cpu"
        pdir = os.path.join(ROOT, cfg["data"]["processed_dir"] + ("_smoke" if a.smoke else ""))
        train, valid, test = (read_jsonl(os.path.join(pdir, f"{s}.jsonl")) for s in ("train", "valid", "test"))
        test_texts = {c: [r["text"][c] for r in test] for c in ALL_EVAL_CONDS}
        revs = revisions()
        det = cfg["detector"]
        trunc, valid_out, history = {}, None, None
        with Timer() as timer:
            if det == "bow":
                from src.models.bow import train_predict
                items = [(r["text"]["clean"], r["target"]) for r in train]
                for op in cfg["train_ops"]:
                    items += [(r["text"][op], r["target"]) for r in train]
                preds = train_predict(cfg, items, test_texts)
                model_rev = None
            elif det == "encoder":
                from src.models.encoder import train_predict
                mid = cfg["model_id"]
                model_rev = revs.get(f"model:{mid}")
                preds, trunc, valid_out, history = train_predict(cfg, train, valid, test_texts, a.seed, device, mid,
                                                                 model_rev, cfg["train_ops"], log, skip_test=a.pilot)
            elif det == "static":
                from src.models.static_tools import score_texts as static_score
                preds = static_score(cfg, test_texts, log)
                model_rev = None
            elif det == "llm":
                from src.models.llm import score_texts
                mid = cfg["llm"]["model_id"]
                model_rev = revs.get(f"model:{mid}")
                preds, trunc = score_texts(cfg, test_texts, device, mid, model_rev, log)
            else:
                raise ValueError(det)

        if a.pilot:
            vy = [r["target"] for r in valid]
            vm = compute_metrics(vy, [int(x) for x in valid_out[0]], [float(x) for x in valid_out[1]],
                                 [r["pair_id"] for r in valid], [r["role"] for r in valid])
            with open(os.path.join(out_dir, f"seed_{a.seed}_pilot.json"), "w") as f:
                json.dump({"condition": name, "seed": a.seed, "config": cfg, "history": history, "valid_clean": vm,
                           "wall_time_sec": round(timer.elapsed, 2)}, f, indent=1)
            log(f"pilot done: valid AUC={vm['auc']:.3f} pair_correct={vm['pair_correct']:.3f}")
            return

        target = [r["target"] for r in test]
        pids = [r["pair_id"] for r in test]
        roles = [r["role"] for r in test]
        metrics, pred_rows = {}, []
        for c in ALL_EVAL_CONDS:
            p, s = preds[c]
            metrics[c] = compute_metrics(target, [int(x) for x in p], [float(x) for x in s], pids, roles)
            for i, r in enumerate(test):
                pred_rows.append({"cond": c, "pair_id": r["pair_id"], "role": r["role"], "target": r["target"],
                                  "pred": int(p[i]), "score": round(float(s[i]), 6)})
        result = {
            "condition": name, "detector": det, "regime": cfg["regime"], "train_ops": cfg["train_ops"],
            "seed": a.seed, "smoke": a.smoke, "config_hash": config_hash(cfg), "config": cfg,
            "dataset_revision": revs.get(f"dataset:{cfg['data']['repo']}"), "model_revision": model_rev,
            "revisions_lock": revs, "package_versions": package_versions(), "hardware": hardware(),
            "wall_time_sec": round(timer.elapsed, 2), "n_test_pairs": len(test) // 2,
            "truncation_share": trunc, "metrics": metrics, "history": history,
        }
        if valid_out is not None and valid:
            vy = [r["target"] for r in valid]
            result["valid_clean"] = compute_metrics(vy, [int(x) for x in valid_out[0]], [float(x) for x in valid_out[1]],
                                                    [r["pair_id"] for r in valid], [r["role"] for r in valid])
        with open(os.path.join(out_dir, f"seed_{a.seed}.json"), "w") as f:
            json.dump(result, f, indent=1)
        write_jsonl(os.path.join(out_dir, f"seed_{a.seed}_predictions.jsonl"), pred_rows)
        m = metrics["clean"]
        log(f"done in {timer.elapsed:.0f}s; clean F1={m['f1']:.3f} pair_correct={m['pair_correct']:.3f}")
    except Exception:
        log("FAILED\n" + traceback.format_exc())
        sys.exit(1)


if __name__ == "__main__":
    main()
