"""Zero-shot vulnerability classification with an open-weight instruct model: compare the next-token logits of
'Yes' and 'No' after the chat prompt (deterministic, no sampling)."""
import numpy as np

SYSTEM = "You are a software security auditor."
USER = ("Does the following C/C++ function contain a security vulnerability? "
        "Answer with exactly one word: Yes or No.\n\n```c\n{code}\n```")


def score_texts(cfg, texts_by_cond, device, model_id, revision, log):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    L = cfg["llm"]
    tok = AutoTokenizer.from_pretrained(model_id, revision=revision, padding_side="left")
    kw = {"revision": revision}
    if L["quantize"] == "4bit" and device.startswith("cuda"):
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_compute_dtype=torch.float16)
        kw["device_map"] = {"": int(device.split(":")[1]) if ":" in device else 0}
    else:
        kw["torch_dtype"] = torch.float16 if device.startswith("cuda") else torch.float32
    model = AutoModelForCausalLM.from_pretrained(model_id, **kw)
    if "device_map" not in kw:
        model = model.to(device)
    model.eval()
    yes_id = tok.encode("Yes", add_special_tokens=False)[0]
    no_id = tok.encode("No", add_special_tokens=False)[0]
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    def prompt(code):
        ids = tok.encode(code, add_special_tokens=False)
        cut = len(ids) > L["max_code_tokens"]
        if cut:
            code = tok.decode(ids[:L["max_code_tokens"]])
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": USER.format(code=code)}]
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True), cut

    out, trunc = {}, {}
    for cond, texts in texts_by_cond.items():
        built = [prompt(t) for t in texts]
        prompts = [b[0] for b in built]
        trunc[cond] = float(np.mean([b[1] for b in built]))
        lens = [len(p) for p in prompts]
        order = sorted(range(len(prompts)), key=lambda i: lens[i])
        scores = np.zeros(len(prompts))
        for s in range(0, len(order), L["batch_size"]):
            idxs = order[s:s + L["batch_size"]]
            enc = tok([prompts[i] for i in idxs], return_tensors="pt", padding=True).to(device if "device_map" not in kw else model.device)
            with torch.no_grad():
                # last position only: the full [batch, length, vocab] logits tensor does not fit in 16 GB
                hidden = model.model(**enc, use_cache=False).last_hidden_state[:, -1, :]
                logits = model.lm_head(hidden).float()
            scores[idxs] = (logits[:, yes_id] - logits[:, no_id]).cpu().numpy()
        out[cond] = ((scores > 0).astype(int), scores)
        log(f"scored {cond}: {len(texts)} functions, flagged {(scores > 0).mean():.3f}")
    del model
    torch.cuda.empty_cache()
    return out, trunc
