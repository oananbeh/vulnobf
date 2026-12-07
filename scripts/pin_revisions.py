"""Resolve current Hub commit hashes for every dataset/model used and store them in configs/revisions.lock.json.
Run once, before the first experiment; all later runs read the lock file and record it in every result file."""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from huggingface_hub import HfApi
from src.utils.common import ROOT

items = [("dataset", "colin/PrimeVul"), ("model", "microsoft/codebert-base"), ("model", "microsoft/unixcoder-base"),
         ("model", "Qwen/Qwen2.5-Coder-7B-Instruct"), ("model", "Qwen/Qwen2.5-Coder-0.5B-Instruct")]
api = HfApi()
lock = {}
for kind, rid in items:
    info = api.dataset_info(rid) if kind == "dataset" else api.model_info(rid)
    lock[f"{kind}:{rid}"] = info.sha
    print(kind, rid, info.sha)
with open(os.path.join(ROOT, "configs", "revisions.lock.json"), "w") as f:
    json.dump(lock, f, indent=1)
