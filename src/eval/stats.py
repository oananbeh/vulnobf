import math

import numpy as np
from scipy import stats


def mcnemar_exact(correct_a, correct_b):
    """Exact two-sided McNemar test on paired boolean correctness vectors. Returns dict with b, c, p, odds ratio and CI.
    b = A correct & B wrong, c = A wrong & B correct. Odds ratio = b / c with a 0.5 continuity correction."""
    a = np.asarray(correct_a, bool)
    b_ = np.asarray(correct_b, bool)
    b = int((a & ~b_).sum())
    c = int((~a & b_).sum())
    n = b + c
    p = 1.0 if n == 0 else float(min(1.0, 2 * stats.binom.cdf(min(b, c), n, 0.5)))
    orr = (b + 0.5) / (c + 0.5)
    se = math.sqrt(1 / (b + 0.5) + 1 / (c + 0.5))
    return {"b": b, "c": c, "p": p, "odds_ratio": orr,
            "or_ci95": (math.exp(math.log(orr) - 1.96 * se), math.exp(math.log(orr) + 1.96 * se))}


def bootstrap_diff(x, y, n_boot=10000, seed=0):
    """x, y: arrays (n_seeds, n_units) or (n_units,) of 0/1 outcomes for two conditions on the same units.
    Returns mean difference (x - y) averaged over seeds and units, with percentile 95% CI from resampling units."""
    x = np.atleast_2d(np.asarray(x, float))
    y = np.atleast_2d(np.asarray(y, float))
    d = (x - y).mean(axis=0)  # per unit, averaged over seeds
    rng = np.random.default_rng(seed)
    n = len(d)
    idx = rng.integers(0, n, size=(n_boot, n))
    boots = d[idx].mean(axis=1)
    return float(d.mean()), (float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)))


def holm(pvals):
    """Holm-Bonferroni adjusted p-values (same order)."""
    p = np.asarray(pvals, float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj.tolist()


def cliffs_delta(x, y):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    gt = sum((xi > y).sum() for xi in x)
    lt = sum((xi < y).sum() for xi in x)
    return float((gt - lt) / (len(x) * len(y)))


def cliff_label(d):
    a = abs(d)
    return "negligible" if a < 0.147 else "small" if a < 0.33 else "medium" if a < 0.474 else "large"


def friedman_nemenyi(matrix, names):
    """matrix: (n_blocks, k_treatments). Returns Friedman statistic, p, mean ranks and Nemenyi pairwise p-values."""
    m = np.asarray(matrix, float)
    n, k = m.shape
    stat, p = stats.friedmanchisquare(*[m[:, j] for j in range(k)])
    ranks = np.apply_along_axis(lambda r: stats.rankdata(-r), 1, m).mean(axis=0)  # rank 1 = highest value
    q = {}
    se = math.sqrt(k * (k + 1) / (6.0 * n))
    for i in range(k):
        for j in range(i + 1, k):
            qs = abs(ranks[i] - ranks[j]) / se * math.sqrt(2)
            q[(names[i], names[j])] = float(stats.studentized_range.sf(qs, k, np.inf))
    return {"chi2": float(stat), "p": float(p), "n_blocks": n, "k": k,
            "mean_ranks": dict(zip(names, ranks.tolist())), "nemenyi_p": q}


def majority(pred_matrix):
    """pred_matrix (n_seeds, n_samples) of 0/1 -> majority vote vector (ties -> 1)."""
    m = np.asarray(pred_matrix)
    return (m.mean(axis=0) >= 0.5).astype(int)
