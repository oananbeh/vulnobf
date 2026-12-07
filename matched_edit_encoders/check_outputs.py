"""Validate the outputs of a package after the HPC run. Standard library only.
  python matched_edit_encoders/check_outputs.py matched --out matched_edit_encoders/out --ckpt matched_edit_encoders/ckpt [--smoke]
  python matched_edit_encoders/check_outputs.py pilot   --out encoder_training_pilot/out --ckpt encoder_training_pilot/ckpt_pilot [--smoke]
Prints PASS/FAIL per check and exits 1 on any FAIL. It validates completeness and integrity; it does not interpret results."""
import argparse, glob, hashlib, json, math, os, struct, sys

fails, passes = [], 0


def ok(cond, msg):
    global passes
    if cond: passes += 1
    else: fails.append(msg); print("FAIL", msg)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""): h.update(b)
    return h.hexdigest()


def safetensors_header(p):
    with open(p, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n))


def check_ckpt(d, epochs, tag):
    m = os.path.join(d, "checkpoint_meta.json")
    ok(os.path.exists(m), f"{tag}: checkpoint_meta.json missing"); 
    if not os.path.exists(m): return
    meta = json.load(open(m))
    ok(meta["epochs"] == epochs, f"{tag}: checkpoint epochs {meta['epochs']} != {epochs}")
    ok(meta["auc_calls_consistent"], f"{tag}: validation-AUC call count {meta['n_auc_calls']} inconsistent with {epochs} epochs; best-epoch selection is not trustworthy")
    ok(len(meta["valid_auc_by_epoch"]) == epochs and all(math.isfinite(x) for x in meta["valid_auc_by_epoch"]), f"{tag}: validation AUC by epoch incomplete")
    for rel, h in meta["files"].items():
        fp = os.path.join(d, rel)
        ok(os.path.exists(fp) and sha(fp) == h, f"{tag}: hash mismatch or missing {rel}")
    st = os.path.join(d, "final", "model.safetensors")
    ok(os.path.exists(st), f"{tag}: final/model.safetensors missing")
    if os.path.exists(st):
        hd = safetensors_header(st); hd.pop("__metadata__", None)
        ok(len(hd) > 100, f"{tag}: safetensors has only {len(hd)} tensors")
        cls = [v["shape"] for k, v in hd.items() if "classifier.out_proj.weight" in k]
        ok(cls and cls[0][0] == 2, f"{tag}: classifier head shape {cls}")
    ok(os.path.exists(os.path.join(d, "final", "config.json")), f"{tag}: final/config.json missing")
    if meta.get("best_valid_auc_epoch") != epochs:
        ok(os.path.isdir(os.path.join(d, "best_val")), f"{tag}: best_val/ missing although best epoch {meta.get('best_valid_auc_epoch')} != last")


def check_env(p, tag):
    ok(os.path.exists(p), f"{tag}: env json missing")
    if not os.path.exists(p): return
    e = json.load(open(p))
    ok(len(e.get("lscpu", "")) > 50, f"{tag}: lscpu empty")
    ok("name" in e.get("nvidia_smi", ""), f"{tag}: nvidia-smi empty")
    ok(any(x.startswith("torch==2.4.1") for x in e["packages"]), f"{tag}: torch 2.4.1 not in package list")
    ok(isinstance(e.get("torch"), dict) and e["torch"].get("num_threads"), f"{tag}: torch thread count missing")
    ok(all(v for v in e["file_sha256"].values()), f"{tag}: some hashed input files were missing: {[k for k, v in e['file_sha256'].items() if not v]}")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("package", choices=["matched", "pilot"])
    ap.add_argument("--out", required=True); ap.add_argument("--ckpt", required=True); ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--expect-runs", type=int, default=None)
    a = ap.parse_args()
    if a.package == "matched":
        runs = sorted(glob.glob(os.path.join(a.out, "*", "seed_*_matched.json")))
        want = a.expect_runs or (1 if a.smoke else 10)
        ok(len(runs) == want, f"expected {want} matched runs, found {len(runs)}")
        n_test = 40 if a.smoke else 435
        for r in runs:
            name, base = os.path.basename(os.path.dirname(r)), r[:-len("_matched.json")]
            d = json.load(open(r)); seed = d["seed"]; tag = f"{name} seed {seed}"
            ep = d["config"]["encoder"]["epochs"]
            ok(ep == (2 if a.smoke else 10), f"{tag}: epochs {ep}")
            ok(len(d["history"]) == ep and all(math.isfinite(h["train_loss"]) for h in d["history"]), f"{tag}: history incomplete")
            ok(all("valid_auc" in h for h in d["history"]), f"{tag}: per-epoch validation AUC missing")
            rows = [json.loads(l) for l in open(base + "_matched_predictions.jsonl")]
            conds = sorted({x["cond"] for x in rows})
            ok(len(conds) == 13, f"{tag}: {len(conds)} conditions (expected 13)")
            ok(len(rows) == 13 * 2 * n_test, f"{tag}: {len(rows)} prediction rows (expected {13 * 2 * n_test})")
            ok(all(math.isfinite(x["score"]) and 0 <= x["score"] <= 1 and x["pred"] in (0, 1) for x in rows), f"{tag}: bad scores or preds")
            by = {(x["cond"], x["pair_id"], x["role"]): x["score"] for x in rows}
            diffs = [abs(by[("indep:strenc", p, r_)] - by[("matched:strenc", p, r_)]) for (c, p, r_) in list(by) if c == "indep:strenc"]
            print(f"info {tag}: negative control (string-encoded texts identical in both builds) max |score diff| = {max(diffs):.2e}")
            ok(max(diffs) < 1e-2, f"{tag}: identical texts scored differently by {max(diffs):.3g}: scoring is not deterministic enough to read small effects")
            clean_flag = sum(x["pred"] for x in rows if x["cond"] == "clean") / (2 * n_test)
            print(f"info {tag}: clean flag rate {clean_flag:.3f}, final train loss {d['history'][-1]['train_loss']:.4f}")
            vp = base + "_valid_predictions.jsonl"
            ok(os.path.exists(vp) and sum(1 for _ in open(vp)) == (80 if a.smoke else 960), f"{tag}: validation predictions missing or wrong size")
            check_env(base + "_env.json", tag)
            check_ckpt(os.path.join(a.ckpt, name, f"seed_{seed}"), ep, tag)
            ok(os.path.exists(base + "_matched.log") and "done" in open(base + "_matched.log").read(), f"{tag}: log missing or run not finished")
    else:
        runs = sorted(glob.glob(os.path.join(a.out, "raw", "*", "seed_*_pilot.json")))
        want = a.expect_runs or (1 if a.smoke else 4)
        ok(len(runs) == want, f"expected {want} pilot runs, found {len(runs)}")
        for r in runs:
            name, base = os.path.basename(os.path.dirname(r)), r[:-len("_pilot.json")]
            d = json.load(open(r)); seed = d["seed"]; tag = f"{name} seed {seed}"
            ep = d["config"]["encoder"]["epochs"]
            ok(ep == (2 if a.smoke else 30), f"{tag}: epochs {ep}")
            ok(d.get("test_split_read") is False and not any(k.startswith("test") and k != "test_split_read" for k in d), f"{tag}: test split flag")
            ok(len(d["history"]) == ep and all("valid_auc" in h and "valid_rank_share" in h and math.isfinite(h["train_loss"]) for h in d["history"]), f"{tag}: history incomplete")
            vp = base + "_valid_predictions.jsonl"
            ok(os.path.exists(vp) and sum(1 for _ in open(vp)) == (80 if a.smoke else 960), f"{tag}: validation predictions missing or wrong size")
            check_env(base + "_env.json", tag)
            check_ckpt(os.path.join(a.ckpt, name, f"seed_{seed}"), ep, tag)
            best = max(h["valid_auc"] for h in d["history"])
            print(f"info {tag}: best validation AUC {best:.4f} at epoch {d['checkpoint'].get('best_valid_auc_epoch')}, final loss {d['history'][-1]['train_loss']:.4f}")
    print(f"\n{passes} checks passed, {len(fails)} failed")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
