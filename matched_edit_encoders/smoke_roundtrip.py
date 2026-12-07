"""Reload a saved final checkpoint and re-score the first validation functions; compare with the saved validation predictions.
Catches empty/corrupt weights and head/tokenizer mismatch. Tolerance is loose on purpose: the original scoring batches by length in fp16.
Usage: python matched_edit_encoders/smoke_roundtrip.py --ckpt DIR/final --valid-pred seed_0_valid_predictions.jsonl --config configs/codebert__T0__v2.yaml"""
import argparse, json, math, os, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from src.utils.common import load_config, read_jsonl, revisions


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True); ap.add_argument("--valid-pred", required=True); ap.add_argument("--config", required=True)
    ap.add_argument("--n", type=int, default=40); ap.add_argument("--tol", type=float, default=0.03)
    a = ap.parse_args()
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    cfg = load_config(a.config); e = cfg["encoder"]; assert e.get("input_mode", "head") == "head"
    mid = cfg["model_id"]; rev = revisions().get(f"model:{mid}")
    tok = AutoTokenizer.from_pretrained(mid, revision=rev); tok.model_max_length = 10 ** 6
    model = AutoModelForSequenceClassification.from_pretrained(a.ckpt, num_labels=2).cuda().eval()
    valid = read_jsonl(os.path.join(ROOT, cfg["data"]["processed_dir"], "valid.jsonl"))
    saved = [json.loads(l) for l in open(a.valid_pred)]
    n = min(a.n, len(saved)); worst = 0.0
    for i in range(n):
        ids = tok(valid[i]["text"]["clean"], add_special_tokens=False, truncation=False)["input_ids"][: e["max_len"] - 2]
        x = torch.tensor([tok.build_inputs_with_special_tokens(ids)]).cuda()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            lg = model(input_ids=x, attention_mask=torch.ones_like(x)).logits.float()[0]
        p = 1 / (1 + math.exp(-float(lg[1] - lg[0])))
        assert saved[i]["pair_id"] == valid[i]["pair_id"] and saved[i]["role"] == valid[i]["role"]
        worst = max(worst, abs(p - saved[i]["score"]))
    print(f"round trip: {n} validation functions, max |probability difference| = {worst:.4f} (tolerance {a.tol})")
    sys.exit(0 if worst <= a.tol else 1)


if __name__ == "__main__":
    main()
