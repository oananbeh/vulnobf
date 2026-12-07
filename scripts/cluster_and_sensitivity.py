#!/usr/bin/env python3
"""Added analyses (post hoc, exploratory; NOT part of the original experiments). Needs numpy and scipy.
Usage: cluster_and_sensitivity.py COMPACT.npz PAIR_METADATA.csv OUT.json [--B 10000]
Inputs: per-pair outcomes (scripts/build_compact_outcomes.py) and results/pair_metadata.csv (project and function lengths from PrimeVul,
written by scripts/recompute_length_baseline.py). Conventions are those of verify_statistics.py: pair-correct = vulnerable flagged and
patched not flagged; pair-level flag of a detector with several seeds = majority over seeds; ranking share = seed-mean of
(score_vuln > score_patched, ties 0.5); differences are clean minus obfuscated unless stated; two-sided bootstrap p = 2*min(P*(d<=0), P*(d>=0)),
floored at 1/B; Holm within detector over the six operators; resampling seed 0.

Sections
 1. Project-clustered bootstrap (resample projects with replacement, B=10,000, common draws for all statistics) for the clean metrics of
    every detector, the 72 RQ1 comparisons (pair-correct and ranking share) with Holm, and the design effect against the pair bootstrap.
 2. Length baseline versus each detector (ranking share, paired; pair-correct, exact McNemar): per-detector Holm, an intersection-union
    test of 'the length rule ranks more pairs correctly than EVERY detector' (p = max of the six one-sided p values, which accounts for
    picking the strongest detector after the fact) and a CI for L - max_j D_j with the maximum recomputed in each resample.
 3. Sensitivity / minimum detectable effect (MDE) for the paired comparisons, not retrospective power: exact McNemar MDE at 80% power for the
    observed discordance rate and for the pair-bootstrap and the cluster-bootstrap standard error (alpha 0.05 and Holm-six 0.05/6), and the
    effect sizes excluded by each 95% interval."""
import csv, json, math, sys
import numpy as np
from scipy import stats

Z = np.load(sys.argv[1]); META = json.loads(bytes(Z["__meta__"]))
MD = list(csv.DictReader(open(sys.argv[2]))); OUT = sys.argv[3]
B = int(sys.argv[sys.argv.index("--B") + 1]) if "--B" in sys.argv else 10000
OPS = ["rename", "strenc", "deadcode", "opaque", "flatten", "allops"]
BASE = {"bow": "bow__T0", "codebert": "codebert__T0", "unixcoder": "unixcoder__T0", "qwen": "qwen__zeroshot",
        "flawfinder": "flawfinder__static", "cppcheck": "cppcheck__static"}
Zq = lambda p: stats.norm.ppf(p)


def A(s, c, t, k): return Z[f"{s}|{c}|{t}|{k}"].astype(float)
def maj(x): return x.mean(0) >= 0.5
def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); out = np.empty(len(p)); run = 0.0
    for r, i in enumerate(o):
        run = max(run, (len(p) - r) * p[i]); out[i] = min(1.0, run)
    return out
def mcn(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    x, y = int((a & ~b).sum()), int((~a & b).sum()); n = x + y
    return x, y, (1.0 if n == 0 else float(min(1.0, 2 * stats.binom.cdf(min(x, y), n, 0.5))))


class Setting:
    def __init__(self, s):
        self.s = s
        rows = sorted((r for r in MD if r["setting"] == s), key=lambda r: int(r["pair_id"]))
        ids = META[f"{s}|{BASE['bow']}"]["pair_ids"]
        assert [int(r["pair_id"]) for r in rows] == ids, "pair metadata not aligned with compact outcomes"
        self.n = len(rows)
        proj = [r["project"] for r in rows]
        self.projects = sorted(set(proj)); pi = {p: i for i, p in enumerate(self.projects)}
        self.g = np.array([pi[p] for p in proj]); self.G = len(self.projects)
        self.size = np.bincount(self.g, minlength=self.G).astype(float)
        rng = np.random.default_rng(0)
        self.cl_counts = rng.multinomial(self.G, [1 / self.G] * self.G, size=B).astype(float)       # cluster resamples
        self.pair_idx = np.random.default_rng(0).integers(0, self.n, size=(B, self.n))               # pair resamples (as the paper)
        lv, lp = np.array([int(r["lexer_tokens_vuln"]) for r in rows]), np.array([int(r["lexer_tokens_patched"]) for r in rows])
        self.L_ok = (lv < lp).astype(float); self.L_rk = (lv < lp) + 0.5 * (lv == lp)
        self.eps_c = np.random.default_rng(1).choice([-1.0, 1.0], size=(B, self.G))                  # cluster sign flips
        self.eps_p = np.random.default_rng(2).choice([-1.0, 1.0], size=(B, self.n))                  # pair sign flips
        self.s_nclust_eff = (self.n ** 2) / float((self.size ** 2).sum())

    def totals(self, x):                       # per-cluster sums of a per-pair vector
        return np.bincount(self.g, weights=x, minlength=self.G)

    def cboot(self, x):                        # cluster-bootstrap distribution of the mean of x
        return (self.cl_counts @ self.totals(x)) / (self.cl_counts @ self.size)

    def pboot(self, x): return x[self.pair_idx].mean(1)

    def signflip(self, d, cluster):
        """Randomisation test of 'obfuscation changes nothing': under it the per-pair difference d is symmetric about 0, so signs can be flipped
        (per pair, which for d in {-1,0,1} is the conditional exact McNemar test, or per project, which respects dependence inside projects)."""
        T = abs(float(d.sum()))
        Ts = np.abs((self.eps_c @ self.totals(d)) if cluster else (self.eps_p @ d))
        return float((1 + (Ts >= T - 1e-12).sum()) / (B + 1))


def pval(bs):
    return float(max(2 * min((bs <= 0).mean(), (bs >= 0).mean()), 1.0 / len(bs)))


def ci(bs): return [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def mcnemar_power(n, psi, delta, alpha):
    """Exact power of the two-sided exact McNemar (binomial) test: n pairs, discordant probability psi, p_b - p_c = delta."""
    th = min(max((psi + delta) / (2 * psi), 0.0), 1.0)
    m = np.arange(0, n + 1); pm = stats.binom.pmf(m, n, psi); pw = 0.0
    for mm in range(1, n + 1):
        if pm[mm] < 1e-12: continue
        k = np.arange(0, mm + 1)
        pk = np.minimum(1.0, 2 * stats.binom.cdf(np.minimum(k, mm - k), mm, 0.5))
        pw += pm[mm] * float(stats.binom.pmf(k, mm, th)[pk <= alpha].sum())
    return pw


def mde_mcnemar(n, psi, alpha, power=0.8):
    lo, hi = 0.0, psi
    if mcnemar_power(n, psi, hi, alpha) < power: return None
    for _ in range(25):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if mcnemar_power(n, psi, mid, alpha) >= power else (mid, hi)
    return hi


out = {"B": B, "settings": {}}
for s in ("chrono", "random"):
    S = Setting(s); R = {"n_pairs": S.n, "n_projects": S.G, "effective_clusters": S.s_nclust_eff,
                         "largest_projects": sorted(((p, int(c)) for p, c in zip(S.projects, S.size)), key=lambda t: -t[1])[:5]}
    # ---- 1. clean metrics, naive vs cluster
    R["clean"] = {}
    for det, c in BASE.items():
        ok_s, rk_s = A(s, c, "clean", "ok"), A(s, c, "clean", "rk")
        row = {}
        for nm, x in (("pair_correct", ok_s.mean(0)), ("ranking_share", rk_s.mean(0))):
            nb, cb = S.pboot(x), S.cboot(x)
            row[nm] = {"est": float(x.mean()), "ci_pair": ci(nb), "ci_cluster": ci(cb), "deff": float(cb.var() / nb.var())}
        R["clean"][det] = row
    xl = {"pair_correct": S.L_ok, "ranking_share": S.L_rk}
    R["clean"]["length"] = {nm: {"est": float(x.mean()), "ci_pair": ci(S.pboot(x)), "ci_cluster": ci(S.cboot(x)),
                                 "deff": float(S.cboot(x).var() / S.pboot(x).var())} for nm, x in xl.items()}
    # ---- 1b. RQ1: 72 comparisons, naive vs cluster, both endpoints
    R["rq1"] = {}
    for det, c in BASE.items():
        rows = {}
        for nm, key in (("pair_correct", "ok"), ("ranking_share", "rk")):
            ps_n, ps_c = [], []
            for op in OPS:
                d = (A(s, c, "clean", key) - A(s, c, op, key)).mean(0)          # seed-averaged per-pair difference
                nb, cb = S.pboot(d), S.cboot(d)
                dm = (maj(A(s, c, "clean", key)).astype(float) - maj(A(s, c, op, key)).astype(float)) if key == "ok" else d
                x_, y_, pm_ = mcn(maj(A(s, c, "clean", key)), maj(A(s, c, op, key))) if key == "ok" else (None, None, None)
                rows.setdefault(op, {})[nm] = {"p_mcnemar_majority": pm_, "bc_majority": [x_, y_], "p_signflip_pair": S.signflip(dm, False),
                                               "p_signflip_cluster": S.signflip(dm, True), "delta": float(d.mean()), "ci_pair": ci(nb), "ci_cluster": ci(cb), "p_pair": pval(nb), "p_cluster": pval(cb),
                                               "se_pair": float(nb.std()), "se_cluster": float(cb.std()), "deff": float(cb.var() / nb.var()) if nb.var() > 0 else None}
                ps_n.append(rows[op][nm]["p_pair"]); ps_c.append(rows[op][nm]["p_cluster"])
            for op, a, b in zip(OPS, holm(ps_n), holm(ps_c)):
                rows[op][nm]["holm_pair"] = float(a); rows[op][nm]["holm_cluster"] = float(b)
            for k_ in ("p_signflip_pair", "p_signflip_cluster") + (("p_mcnemar_majority",) if nm == "pair_correct" else ()):
                for op, a in zip(OPS, holm([rows[o][nm][k_] for o in OPS])): rows[op][nm]["holm_" + k_[2:]] = float(a)
        R["rq1"][det] = rows
    # ---- 2. length vs detectors
    L = {}
    for nm, key, xl_ in (("ranking_share", "rk", S.L_rk), ("pair_correct", "ok", S.L_ok)):
        dist, per = [], {}
        for det, c in BASE.items():
            xd = A(s, c, "clean", key).mean(0); d = xl_ - xd
            cb, nb = S.cboot(d), S.pboot(d)
            per[det] = {"detector": float(xd.mean()), "length": float(xl_.mean()), "diff": float(d.mean()), "ci_cluster": ci(cb), "ci_pair": ci(nb),
                        "p_two_cluster": pval(cb), "p_one_cluster": float(max((cb <= 0).mean(), 1.0 / B)), "p_one_pair": float(max((nb <= 0).mean(), 1.0 / B))}
            dist.append(cb)
        names = list(BASE)
        for nme, a in zip(names, holm([per[k]["p_two_cluster"] for k in names])): per[nme]["holm_cluster"] = float(a)
        # intersection-union: reject 'some detector is at least as good as length' iff every one-sided p is small
        iut = float(max(per[k]["p_one_cluster"] for k in names))
        # strongest detector chosen inside each resample
        best_idx = max(names, key=lambda k: per[k]["detector"])
        xs = np.stack([S.cboot(A(s, BASE[k], "clean", key).mean(0)) for k in names])          # detectors' resampled means
        xlb = S.cboot(xl_)
        dmax = xlb - xs.max(0)
        L[nm] = {"per_detector": per, "strongest_detector_observed": best_idx,
                 "diff_vs_strongest_observed": per[best_idx]["diff"], "iut_p_one_sided": iut,
                 "diff_vs_max_detector_resampled": {"est": float(xl_.mean() - max(per[k]["detector"] for k in names)), "ci_cluster": ci(dmax)}}
    # pair-correct exact McNemar (independent pairs): length flag vs detector majority flag
    for det, c in BASE.items():
        b_, c_, p = mcn(S.L_ok > 0, maj(A(s, c, "clean", "ok")))
        L["pair_correct"]["per_detector"][det]["mcnemar"] = {"length_only": b_, "detector_only": c_, "p": p}
    R["length_vs_detectors"] = L
    # ---- 3. sensitivity / MDE
    R["mde"] = {}
    n = S.n
    for det, c in BASE.items():
        cl_ok = maj(A(s, c, "clean", "ok"))
        rows = {}
        for op in OPS:
            ob = maj(A(s, c, op, "ok")); psi = float((cl_ok != ob).mean())
            r = R["rq1"][det][op]
            row = {"discordance_psi": psi, "observed_delta_pair_correct": r["pair_correct"]["delta"]}
            for a_nm, a in (("alpha_0.05", 0.05), ("alpha_0.05_over_6", 0.05 / 6)):
                m = mde_mcnemar(n, psi, a) if psi > 0 else None
                row[f"mde_exact_{a_nm}"] = m
                dfe = r["pair_correct"]["deff"]
                row[f"mde_exact_cluster_adjusted_{a_nm}"] = None if m is None or dfe is None else float(m * math.sqrt(max(1.0, dfe)))   # exact MDE inflated by the design effect of this comparison
                se_p, se_c = r["pair_correct"]["se_pair"], r["pair_correct"]["se_cluster"]
                z = Zq(1 - a / 2) + Zq(0.8)
                row[f"mde_normal_pair_correct_cluster_{a_nm}_unreliable_when_sparse"] = float(z * se_c)
                row[f"mde_rank_pair_{a_nm}"] = float(z * r["ranking_share"]["se_pair"]); row[f"mde_rank_cluster_{a_nm}"] = float(z * r["ranking_share"]["se_cluster"])
            row["excluded_beyond_pair_correct_cluster_ci"] = float(max(abs(r["pair_correct"]["ci_cluster"][0]), abs(r["pair_correct"]["ci_cluster"][1])))
            row["excluded_beyond_ranking_cluster_ci"] = float(max(abs(r["ranking_share"]["ci_cluster"][0]), abs(r["ranking_share"]["ci_cluster"][1])))
            rows[op] = row
        R["mde"][det] = rows
    out["settings"][s] = R
json.dump(out, open(OUT, "w"), indent=1)

# ---------------------------------------------------------------- printed summary
for s, R in out["settings"].items():
    print(f"\n=== {s}: {R['n_pairs']} pairs, {R['n_projects']} projects, effective clusters {R['effective_clusters']:.1f}; largest {R['largest_projects'][:3]}")
    print("clean metrics (est [pair CI] [cluster CI] DEFF):")
    for det, v in R["clean"].items():
        for nm in ("pair_correct", "ranking_share"):
            x = v[nm]; print(f"  {det:10s} {nm:13s} {x['est']:.3f} [{x['ci_pair'][0]:.3f},{x['ci_pair'][1]:.3f}] [{x['ci_cluster'][0]:.3f},{x['ci_cluster'][1]:.3f}] DEFF {x['deff']:.2f}")
    for nm in ("ranking_share", "pair_correct"):
        Lr = R["length_vs_detectors"][nm]
        print(f"length minus detector, {nm}: strongest observed = {Lr['strongest_detector_observed']}, diff {Lr['diff_vs_strongest_observed']:+.3f}; "
              f"max-over-detectors-resampled diff {Lr['diff_vs_max_detector_resampled']['est']:+.3f} CI {Lr['diff_vs_max_detector_resampled']['ci_cluster']}; IUT one-sided p {Lr['iut_p_one_sided']:.4f}")
        for det, v in Lr["per_detector"].items():
            print(f"   {det:10s} diff {v['diff']:+.3f} cluster CI [{v['ci_cluster'][0]:+.3f},{v['ci_cluster'][1]:+.3f}] p2 {v['p_two_cluster']:.4f} holm {v['holm_cluster']:.4f}" +
                  (f"  McNemar L-only/D-only {v['mcnemar']['length_only']}/{v['mcnemar']['detector_only']} p {v['mcnemar']['p']:.3g}" if "mcnemar" in v else ""))
    print("RQ1 survivors (Holm within detector < 0.05): pair-correct naive / cluster; ranking share naive / cluster")
    for nm in ("pair_correct", "ranking_share"):
        for k_ in (("holm_mcnemar_majority",) if nm == "pair_correct" else ()) + ("holm_signflip_pair", "holm_signflip_cluster", "holm_pair", "holm_cluster"):
            sv = [(d, o, round(x[nm][k_], 4)) for d, r in R["rq1"].items() for o, x in r.items() if x[nm][k_] < 0.05]
            print(f"  {nm:13s} {k_:24s} {len(sv)} {sv}")
    ms = [(d, o, v["mde_exact_alpha_0.05"], v["mde_exact_cluster_adjusted_alpha_0.05"], v["mde_rank_cluster_alpha_0.05"]) for d, r in R["mde"].items() for o, v in r.items()]
    print("MDE (80% power, alpha 0.05) per detector: median over operators of [exact pair-correct (independent pairs), exact x sqrt(DEFF), cluster-normal ranking share]; nan = 80% power not reachable")
    for d in R["mde"]:
        v = [m for m in ms if m[0] == d]
        f = lambda i: np.nanmedian([np.nan if x[i] is None else x[i] for x in v])
        print(f"   {d:10s} {f(2):.3f} {f(3):.3f} {f(4):.3f}")
