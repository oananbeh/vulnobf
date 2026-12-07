"""Apply the pre-specified decision rule of encoder_training_pilot/README.md to the validation-only 30-epoch pilot. Standard library only.
Usage: python encoder_training_pilot/analyze_pilot.py encoder_training_pilot/out --json decision.json [--smoke]
Reads out/raw/<cond>/seed_<k>_pilot.json. Uses only validation quantities; the test split is not an input.

Rule (fixed before any run; README):
  per encoder, G = mean over pilot seeds of (best validation AUC over the 30 epochs) - B_auc, B_auc = mean final-epoch validation AUC of the five
  10-epoch seeds (chronological; CodeBERT 0.5328, UniXcoder 0.5730; recomputed from results/raw, see below).
  A full 30-epoch test run is warranted only if G >= 0.02 AND the validation ranking share at the best-AUC epoch (mean over seeds)
  exceeds B_rank (10-epoch mean final-epoch validation ranking share: CodeBERT 0.5777, UniXcoder 0.6127).
  Memorisation flag: final training loss < 0.3 while validation AUC at the last epoch is below its best.
Clarification added before the run (not a change): 'ranking share rises' is read as 'best-AUC-epoch ranking share > B_rank'.
Supplementary (not part of the rule): final-epoch AUC of the 30-epoch run, and the same best-over-epochs statistic for the 10-epoch seeds,
because a maximum over 30 epochs is optimistically biased against a single final-epoch value."""
import argparse, glob, json, os, statistics as st

BASE = {"codebert": {"auc": 0.5328, "rank": 0.5777}, "unixcoder": {"auc": 0.5730, "rank": 0.6127}}   # results/raw, T0__v2, seeds 0-4, chronological


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("out_dir"); ap.add_argument("--json", required=True); ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    res = {}
    for enc in ("codebert", "unixcoder"):
        fs = sorted(glob.glob(os.path.join(a.out_dir, "raw", f"{enc}__T0__pilot30*", "seed_*_pilot.json")))
        if not fs: continue
        runs = [json.load(open(f)) for f in fs]
        best = []
        for r in runs:
            h = r["history"]; i = max(range(len(h)), key=lambda j: h[j]["valid_auc"])
            best.append({"seed": r["seed"], "best_epoch": h[i]["epoch"], "best_auc": h[i]["valid_auc"], "rank_at_best": h[i]["valid_rank_share"],
                         "final_auc": h[-1]["valid_auc"], "final_rank": h[-1]["valid_rank_share"], "final_loss": h[-1]["train_loss"],
                         "min_loss": min(x["train_loss"] for x in h)})
        m = lambda k: st.mean(b[k] for b in best)
        G = m("best_auc") - BASE[enc]["auc"]
        out = {"seeds": [b["seed"] for b in best], "per_seed": best, "mean_best_auc": m("best_auc"), "gain_vs_10_epoch": G,
               "mean_rank_at_best": m("rank_at_best"), "baseline": BASE[enc],
               "gain_ok": G >= 0.02, "rank_ok": m("rank_at_best") > BASE[enc]["rank"],
               "memorisation_flag": any(b["final_loss"] < 0.3 and b["final_auc"] < b["best_auc"] for b in best),
               "supplementary_mean_final_epoch_auc": m("final_auc")}
        out["full_test_run_warranted"] = bool(out["gain_ok"] and out["rank_ok"] and not out["memorisation_flag"])
        res[enc] = out
        print(f"{enc}: seeds {out['seeds']}  mean best val AUC {out['mean_best_auc']:.4f} (10-epoch mean {BASE[enc]['auc']})  gain {G:+.4f} "
              f"(need >= 0.02: {out['gain_ok']})  rank at best {out['mean_rank_at_best']:.4f} (> {BASE[enc]['rank']}: {out['rank_ok']})  "
              f"memorisation {out['memorisation_flag']}  -> test run warranted: {out['full_test_run_warranted']}")
        for b in best:
            print(f"   seed {b['seed']}: best epoch {b['best_epoch']} AUC {b['best_auc']:.4f} rank {b['rank_at_best']:.4f}; final AUC {b['final_auc']:.4f}, final loss {b['final_loss']:.3f}")
    if a.smoke:
        print("(smoke output: the decision above is meaningless)")
    json.dump(res, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
