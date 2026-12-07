"""Write synthetic raw results (random predictions) in the exact output schema to exercise scripts/analyze.py.
Output goes to a temporary directory chosen by the caller, never to results/."""
import json, os, random, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.eval.metrics import compute_metrics
from src.utils.common import ALL_EVAL_CONDS, OPS, TEST_CONDS


def make(res_dir, n_pairs=120, seed=0, suffix=""):
    rng = np.random.default_rng(seed)
    conds = {}
    for det in ("codebert", "unixcoder"):
        for reg in ["T0", "Tall"] + [f"Tho_{k}" for k in OPS]:
            conds[f"{det}__{reg}"] = ("encoder", reg, [0, 1, 2, 3, 4])
    conds["bow__T0"] = ("bow", "T0", [0]); conds["bow__Tall"] = ("bow", "Tall", [0]); conds["qwen__zeroshot"] = ("llm", "zeroshot", [0])
    pids = [p for p in range(n_pairs) for _ in (0, 1)]
    roles = ["vuln", "patched"] * n_pairs
    target = [1, 0] * n_pairs
    for name, (det, reg, seeds) in conds.items():
        d = os.path.join(res_dir, "raw", name + suffix)
        os.makedirs(d, exist_ok=True)
        for s in seeds:
            metrics, rows = {}, []
            for tc in ALL_EVAL_CONDS:
                base_acc = 0.62
                op = tc.split(":")[-1]
                if op != "clean":
                    base_acc -= 0.08
                    if reg == "Tall" or reg == f"Tho_{op}" or (reg.startswith("Tho_") and reg[4:] != op):
                        base_acc += 0.05 if reg in ("Tall",) or reg == f"Tho_{op}" else 0.0
                if tc.startswith("norm"):
                    base_acc += 0.04
                sc = rng.normal(0, 1, size=2 * n_pairs) + np.array(target) * (2 * base_acc - 1) * 2 - 0.1
                pred = (sc > 0).astype(int)
                metrics[tc] = compute_metrics(target, pred.tolist(), sc.tolist(), pids, roles)
                rows += [{"cond": tc, "pair_id": pids[i], "role": roles[i], "target": target[i], "pred": int(pred[i]),
                          "score": float(sc[i])} for i in range(2 * n_pairs)]
            res = {"condition": name + suffix, "detector": det, "regime": reg, "seed": s, "smoke": True, "metrics": metrics,
                   "truncation_share": {c: 0.1 for c in TEST_CONDS}, "n_test_pairs": n_pairs}
            json.dump(res, open(os.path.join(d, f"seed_{s}.json"), "w"))
            with open(os.path.join(d, f"seed_{s}_predictions.jsonl"), "w") as f:
                for r in rows:
                    f.write(json.dumps(r) + "\n")
    json.dump({"test": {"n_functions": 2 * n_pairs, "n_pairs": n_pairs, "ops": {o: {"changed": 200, "changed_rate": 0.83, "structural_ok": 240, "changed_and_structural_ok": 200} for o in OPS + ["allops"]}}},
              open(os.path.join(res_dir, "preservation.json"), "w"))
    return res_dir
