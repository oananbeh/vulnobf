"""Pre-flight for the pinned-environment audit. Run from the repo root inside the project venv with HF_HUB_OFFLINE=1.
Fails (exit 1) when a library version differs from the pinned one, or when the tokenizer that
scripts/failure_analysis.py would load (AutoTokenizer.from_pretrained(<repo id>), no revision argument) is not the
snapshot pinned in configs/revisions.lock.json. Changes nothing."""
import hashlib
import importlib
import json
import os
import platform
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
WANT = {"numpy": "1.26.4", "scipy": "1.14.1", "sklearn": "1.5.2", "pandas": "2.2.2", "transformers": "4.44.2",
        "tokenizers": "0.19.1", "huggingface_hub": "0.24.6", "torch": "2.4.1"}
bad = []
print("python", platform.python_version(), platform.platform())
for m, w in WANT.items():
    v = importlib.import_module(m).__version__
    ok = v.split("+")[0] == w
    print(f"{m:16s} {v:14s} want {w:8s} {'OK' if ok else 'MISMATCH'}")
    if not ok:
        bad.append(m)
print("HF_HUB_OFFLINE =", os.environ.get("HF_HUB_OFFLINE"))
lock = json.load(open(os.path.join(REPO, "configs", "revisions.lock.json")))
from huggingface_hub.constants import HF_HUB_CACHE
from transformers import AutoTokenizer
from transformers.utils import cached_file
print("HF cache:", HF_HUB_CACHE)
for rid in ("microsoft/codebert-base", "microsoft/unixcoder-base"):
    sha = lock["model:" + rid]
    d = os.path.join(HF_HUB_CACHE, "models--" + rid.replace("/", "--"))
    snap = os.path.join(d, "snapshots", sha)
    ref = os.path.join(d, "refs", "main")
    print(f"\n{rid}\n  pinned revision : {sha}\n  snapshot present: {os.path.isdir(snap)}")
    print("  snapshot files  :", sorted(os.listdir(snap)) if os.path.isdir(snap) else None)
    print("  refs/main       :", open(ref).read().strip() if os.path.exists(ref) else "(missing)")
    try:
        t = AutoTokenizer.from_pretrained(rid)
        p = cached_file(rid, "vocab.json")
        got = p.split("snapshots" + os.sep)[1].split(os.sep)[0]
        fp = hashlib.sha256(json.dumps(sorted(t.get_vocab().items())).encode()).hexdigest()[:16]
        print(f"  loaded          : {type(t).__name__}, vocab {len(t)}, resolved revision {got}, vocab sha256[:16] {fp}")
        print("  ids of 'int main(void){return 0;}':", t("int main(void){return 0;}", add_special_tokens=False)["input_ids"])
        if got != sha:
            print("  PROBLEM: resolved revision differs from the pinned one")
            bad.append(rid)
    except Exception as e:
        print("  PROBLEM: tokenizer failed to load:", type(e).__name__, e)
        bad.append(rid)
if bad:
    print("\nPRE-FLIGHT FAILED:", bad)
    sys.exit(1)
print("\nPRE-FLIGHT OK")
