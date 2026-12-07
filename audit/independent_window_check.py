"""Independent check of the encoder-window statistics, using the tokenizers of the pinned snapshots (loaded by path).
Same definitions as scripts/failure_analysis.py (content window 510 tokens; first_diff = length of the common prefix of
the two token-id lists). Also computes the regex-proxy version for comparison. Reads data/processed*/test.jsonl only."""
import argparse
import difflib
import json
import os
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO)
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer
from src.models.bow import TOKEN

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
a = ap.parse_args()
lock = json.load(open(os.path.join(REPO, "configs", "revisions.lock.json")))
res = {}
for setting, pdir in (("chrono", "data/processed"), ("random", "data/processed_random")):
    rows = [json.loads(l) for l in open(os.path.join(REPO, pdir, "test.jsonl"))]
    pairs = {}
    for r in rows:
        pairs.setdefault(r["pair_id"], {})[r["role"]] = r["text"]["clean"]
    pairs = {k: v for k, v in pairs.items() if "vuln" in v and "patched" in v}
    res[setting] = {"n_pairs": len(pairs)}
    for name in ("microsoft/codebert-base", "microsoft/unixcoder-base"):
        path = snapshot_download(name, revision=lock["model:" + name], local_files_only=True)
        tok = AutoTokenizer.from_pretrained(path)
        tok.model_max_length = 10 ** 6
        ident = beyond = proxy_beyond = ident_text = 0
        ratio = []
        for d in pairs.values():
            a_, b_ = d["vuln"], d["patched"]
            ia, ib = (tok(s, add_special_tokens=False, truncation=False)["input_ids"] for s in (a_, b_))
            k = 0
            while k < min(len(ia), len(ib)) and ia[k] == ib[k]:
                k += 1
            ident += ia[:510] == ib[:510]
            beyond += k > 510
            ident_text += a_ == b_
            ta, tb = TOKEN.findall(a_), TOKEN.findall(b_)
            ops = [o for o in difflib.SequenceMatcher(a=ta, b=tb, autojunk=False).get_opcodes() if o[0] != "equal"]
            proxy_beyond += (ops[0][1] if ops else 0) > 510
            ratio.append(len(ia) / max(len(ta), 1))
        n = len(pairs)
        res[setting][name] = {"revision": lock["model:" + name], "share_identical_first_510_tokens": ident / n,
                              "share_first_diff_beyond_510_model_tokens": beyond / n,
                              "share_first_diff_beyond_510_regex_proxy": proxy_beyond / n,
                              "share_identical_clean_text": ident_text / n,
                              "mean_model_tokens_per_regex_token": sum(ratio) / n}
json.dump(res, open(a.out, "w"), indent=1)
print(json.dumps(res, indent=1))
