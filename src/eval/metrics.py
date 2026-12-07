import numpy as np


def _auc(y, s):
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y)
    if len(set(y.tolist())) < 2:
        return float("nan")
    return float(roc_auc_score(y, s))


def compute_metrics(target, pred, score, pair_ids, roles):
    """target/pred/score/pair_ids/roles are aligned lists. Returns a dict with counts and rates."""
    y = np.asarray(target)
    p = np.asarray(pred)
    n = len(y)
    tp = int(((p == 1) & (y == 1)).sum())
    fp = int(((p == 1) & (y == 0)).sum())
    fn = int(((p == 0) & (y == 1)).sum())
    tn = int(((p == 0) & (y == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    by_pair = {}
    for pid, role, pr in zip(pair_ids, roles, p):
        by_pair.setdefault(pid, {})[role] = int(pr)
    pc = pv = pb = pr_ = 0
    for d in by_pair.values():
        v, q = d["vuln"], d["patched"]
        pc += v == 1 and q == 0
        pv += v == 1 and q == 1
        pb += v == 0 and q == 0
        pr_ += v == 0 and q == 1
    npairs = len(by_pair)
    return {
        "n": n, "n_pairs": npairs, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "accuracy": (tp + tn) / n, "precision": prec, "recall": rec, "f1": f1, "auc": _auc(y, score),
        "pair_correct": pc / npairs, "pair_both_vuln": pv / npairs, "pair_both_benign": pb / npairs,
        "pair_reverse": pr_ / npairs,
        "pair_counts": {"correct": int(pc), "both_vuln": int(pv), "both_benign": int(pb), "reverse": int(pr_),
                        "total": npairs},
    }


def pair_correct_vector(target, pred, pair_ids, roles, order):
    """Boolean vector over `order` (list of pair ids): True when the vulnerable member was flagged and the patched one not."""
    d = {}
    for pid, role, pr in zip(pair_ids, roles, pred):
        d.setdefault(pid, {})[role] = int(pr)
    return np.array([d[k]["vuln"] == 1 and d[k]["patched"] == 0 for k in order], dtype=bool)
