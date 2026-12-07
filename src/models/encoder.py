"""Fine-tune a code encoder (CodeBERT / UniXcoder) for binary vulnerability classification.
Training uses on-the-fly sampling of the text variant per sample and epoch from {clean} + allowed obfuscation operators.

Scoring: every function is cut into windows of (max_len - 2) content tokens (non-overlapping, at most `max_chunks`).
Each window gets a logit difference s = logit_vuln - logit_benign; the function score is the maximum over its windows and
the loss is binary cross-entropy on that score. With input_mode "head" (one window) this is identical to the softmax
cross-entropy of the original two-class head, so earlier results are reproduced by the default settings."""
import random

import numpy as np


def chunk_ids(ids, width, max_chunks):
    """Split a token id list into consecutive windows of `width` tokens, keeping at most `max_chunks`.
    Returns (windows, truncated). An empty input yields one empty window."""
    if not ids:
        return [[]], False
    wins = [ids[i:i + width] for i in range(0, len(ids), width)]
    return wins[:max_chunks], len(wins) > max_chunks


def _encode_all(tok, texts, max_len, max_chunks):
    """Tokenize without truncation and window. Returns (list of windows-with-special-tokens per text, list of bool)."""
    enc = tok(texts, add_special_tokens=False, truncation=False, padding=False)["input_ids"]
    out, trunc = [], []
    for ids in enc:
        wins, t = chunk_ids(ids, max_len - 2, max_chunks)
        out.append([tok.build_inputs_with_special_tokens(w) for w in wins])
        trunc.append(t)
    return out, trunc


def _batches(order, bs):
    for i in range(0, len(order), bs):
        yield order[i:i + bs]


def max_over_groups(scores, group, n_groups):
    """Differentiable max of `scores` (1-D tensor) per group index."""
    import torch
    out = torch.full((n_groups,), -1e4, dtype=scores.dtype, device=scores.device)
    return out.scatter_reduce(0, group, scores, reduce="amax", include_self=False)


def _pair_rank_share(y, s, pair_ids, roles):
    by = {}
    for yy, ss, p, r in zip(y, s, pair_ids, roles):
        by.setdefault(p, {})[r] = ss
    v = [d["vuln"] > d["patched"] for d in by.values()]
    t = [d["vuln"] == d["patched"] for d in by.values()]
    return float((sum(v) + 0.5 * sum(t)) / max(len(by), 1))


def train_predict(cfg, train_rows, valid_rows, test_texts, seed, device, model_id, revision, train_ops, log,
                  skip_test=False):
    import torch
    from sklearn.metrics import roc_auc_score
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup)
    e = cfg["encoder"]
    mode = e.get("input_mode", "head")
    max_chunks = 1 if mode == "head" else int(e.get("max_chunks", 4))
    accum = int(e.get("grad_accum", 1))
    micro = max(e["batch_size"] // accum, 1)
    tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
    tok.model_max_length = 10 ** 6
    model = AutoModelForSequenceClassification.from_pretrained(model_id, num_labels=2, revision=revision).to(device)
    allowed = ["clean"] + list(train_ops)
    if e.get("train_limit_pairs"):  # first N pairs (rows are stored vulnerable, patched, vulnerable, patched, ...)
        train_rows = train_rows[:2 * int(e["train_limit_pairs"])]

    log(f"mode={mode} max_chunks={max_chunks} lr={e['lr']} epochs={e['epochs']} batch={e['batch_size']} "
        f"accum={accum} train_n={len(train_rows)}; tokenizing training variants: {allowed}")
    tr = {c: _encode_all(tok, [r["text"][c] for r in train_rows], e["max_len"], max_chunks)[0] for c in allowed}
    tr_y = [r["target"] for r in train_rows]

    opt = torch.optim.AdamW(model.parameters(), lr=e["lr"], weight_decay=e["weight_decay"])
    steps = e["epochs"] * ((len(train_rows) + e["batch_size"] - 1) // e["batch_size"])
    sched = get_linear_schedule_with_warmup(opt, int(e["warmup_ratio"] * steps), steps)
    use_amp = bool(e.get("fp16", True)) and device.startswith("cuda")
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    gen = torch.Generator().manual_seed(seed)

    def fn_scores(func_windows):
        """func_windows: list (functions) of lists (windows of ids). Returns tensor of function scores."""
        flat, grp = [], []
        for g, wins in enumerate(func_windows):
            for w in wins:
                flat.append(w)
                grp.append(g)
        b = tok.pad({"input_ids": flat}, return_tensors="pt")
        x, m = b["input_ids"].to(device), b["attention_mask"].to(device)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            lg = model(input_ids=x, attention_mask=m).logits.float()
        s = lg[:, 1] - lg[:, 0]
        return max_over_groups(s, torch.tensor(grp, device=device), len(func_windows))

    @torch.no_grad()
    def predict(rows_or_texts, is_text=True):
        model.eval()
        texts = rows_or_texts
        wins, trunc = _encode_all(tok, texts, e["max_len"], max_chunks)
        order = sorted(range(len(wins)), key=lambda i: sum(len(w) for w in wins[i]))
        sc = np.zeros(len(wins))
        step = max(e["eval_batch_size"] // max_chunks, 1)
        for idxs in _batches(order, step):
            sc[idxs] = fn_scores([wins[i] for i in idxs]).cpu().numpy()
        return sc, float(np.mean(trunc))

    def valid_metrics():
        vy = [r["target"] for r in valid_rows]
        sc, _ = predict([r["text"]["clean"] for r in valid_rows])
        auc = float(roc_auc_score(vy, sc)) if len(set(vy)) > 1 else float("nan")
        rank = _pair_rank_share(vy, sc, [r["pair_id"] for r in valid_rows], [r["role"] for r in valid_rows])
        acc = float(np.mean((sc >= 0).astype(int) == np.asarray(vy)))
        return {"auc": auc, "rank_share": rank, "accuracy": acc}, sc

    history = []
    for epoch in range(e["epochs"]):
        model.train()
        rng = random.Random(seed * 1_000_003 + epoch)
        variant = [rng.choice(allowed) for _ in train_rows]
        perm = torch.randperm(len(train_rows), generator=gen).tolist()
        total, nb = 0.0, 0
        for idxs in _batches(perm, e["batch_size"]):
            opt.zero_grad(set_to_none=True)
            bl = 0.0
            for sub in _batches(idxs, micro):
                s = fn_scores([tr[variant[i]][i] for i in sub])
                y = torch.tensor([float(tr_y[i]) for i in sub], device=device)
                loss = torch.nn.functional.binary_cross_entropy_with_logits(s, y) * (len(sub) / len(idxs))
                scaler.scale(loss).backward()
                bl += float(loss)
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), e["grad_clip"])
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += bl
            nb += 1
        rec = {"epoch": epoch + 1, "train_loss": total / max(nb, 1)}
        if valid_rows and e.get("eval_each_epoch", False):
            rec.update({f"valid_{k}": v for k, v in valid_metrics()[0].items()})
        history.append(rec)
        log(f"epoch {epoch + 1}/{e['epochs']} mean loss {rec['train_loss']:.4f}" +
            "".join(f" {k}={v:.3f}" for k, v in rec.items() if k.startswith("valid_")))

    out, trunc_share, valid = {}, {}, None
    if not skip_test:
        for cond, texts in test_texts.items():
            sc, ts = predict(texts)
            out[cond] = ((sc >= 0).astype(int), 1 / (1 + np.exp(-sc)))
            trunc_share[cond] = ts
    if valid_rows and not e.get("eval_each_epoch", False):
        sc, _ = predict([r["text"]["clean"] for r in valid_rows])
        valid = ((sc >= 0).astype(int), 1 / (1 + np.exp(-sc)))
    elif valid_rows:
        sc = valid_metrics()[1]
        valid = ((sc >= 0).astype(int), 1 / (1 + np.exp(-sc)))
    del model
    torch.cuda.empty_cache()
    return out, trunc_share, valid, history
