"""Generate one YAML per experimental condition (detector x training regime). Run once; files are committed."""
import argparse, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import yaml
from src.utils.common import OPS, ROOT

ap = argparse.ArgumentParser()
ap.add_argument("--v2", action="store_true", help="encoder rerun: write *__v2 encoder conditions with the settings below")
ap.add_argument("--static", action="store_true", help="also write the static-analyser conditions")
ap.add_argument("--mode", default="chunks", choices=["head", "chunks"])
ap.add_argument("--lr", type=float, default=2e-5)
ap.add_argument("--epochs", type=int, default=10)
ap.add_argument("--max-chunks", type=int, default=4)
ap.add_argument("--grad-accum", type=int, default=4)
args = ap.parse_args()
out = os.path.join(ROOT, "configs")
regimes = {"T0": []}
for k in OPS:
    regimes[f"Tho_{k}"] = [o for o in OPS if o != k]   # trained on clean + four operators, operator k held out
regimes["Tall"] = list(OPS)


def dump(name, d):
    if args.v2:
        name = name + "__v2"
        d = dict(d, condition=d["condition"] + "__v2",
                 encoder={"input_mode": args.mode, "max_chunks": args.max_chunks, "lr": args.lr, "epochs": args.epochs,
                          "grad_accum": args.grad_accum, "eval_each_epoch": True})
    with open(os.path.join(out, f"{name}.yaml"), "w") as f:
        yaml.safe_dump(d, f, sort_keys=False)
    # second setting: random pair split of the pooled PrimeVul pairs (data/processed_random)
    d2 = dict(d)
    d2["condition"] = d["condition"] + "__rnd"
    d2["data"] = {"processed_dir": "data/processed_random"}
    with open(os.path.join(out, f"{name}__rnd.yaml"), "w") as f:
        yaml.safe_dump(d2, f, sort_keys=False)


if args.static:
    for tool, extra in (("flawfinder", {"minlevel": 1}), ("cppcheck", {"enable": "warning,portability"})):
        dump(f"{tool}__static", {"condition": f"{tool}__static", "detector": "static", "regime": "static",
                                 "train_ops": [], "seeds": [0], "static": dict(extra, tool=tool)})
    print("wrote static configs")
    sys.exit(0)

for det, model in [("codebert", "microsoft/codebert-base"), ("unixcoder", "microsoft/unixcoder-base")]:
    for reg, ops in regimes.items():
        dump(f"{det}__{reg}", {"condition": f"{det}__{reg}", "detector": "encoder", "model_id": model,
                               "regime": reg, "train_ops": ops})
for reg in (() if args.v2 else ("T0", "Tall")):
    dump(f"bow__{reg}", {"condition": f"bow__{reg}", "detector": "bow", "regime": reg,
                         "train_ops": regimes[reg], "seeds": [0]})
if not args.v2:
  dump("qwen__zeroshot", {"condition": "qwen__zeroshot", "detector": "llm", "regime": "zeroshot", "train_ops": [],
                          "seeds": [0]})
print(sorted(f for f in os.listdir(out) if f.endswith(".yaml")))
