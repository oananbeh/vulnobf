"""End-to-end smoke test that needs neither network nor GPU:
1. synthetic fixtures -> data preparation with obfuscation + normalization
2. bag-of-words detector through run_one.py (--smoke)
3. analysis script on synthetic results in the full output schema (exercises every statistic)
Neural detectors need model downloads and are covered by `bash scripts/run_all.sh --smoke` on the target machine."""
import json, os, subprocess, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, ROOT); sys.path.insert(0, HERE)
from make_fixtures import main as make_fixtures
from make_fake_results import make


def sh(cmd, **kw):
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT, **kw)
    assert r.returncode == 0, f"{' '.join(cmd)}\n{r.stdout[-1500:]}\n{r.stderr[-1500:]}"
    return r.stdout


def test_pipeline():
    fx = make_fixtures()
    sh([sys.executable, "-m", "src.data.prepare", "--smoke", "--fixtures", fx, "--compile-check", "--jobs", "2"])
    sh([sys.executable, "-m", "src.data.prepare", "--smoke", "--fixtures", fx, "--split-mode", "random"])
    rp = json.load(open(os.path.join(ROOT, "data", "processed_random_smoke", "preservation.json")))
    assert rp["train"]["pairing"]["mode"] == "random"
    pres = json.load(open(os.path.join(ROOT, "data", "processed_smoke", "preservation.json")))
    assert pres["test"]["ops"]["allops"]["changed_rate"] > 0.9
    with tempfile.TemporaryDirectory() as tmp:
        for cfg in ("bow__T0", "bow__Tall"):
            sh([sys.executable, "scripts/run_one.py", "--config", f"configs/{cfg}.yaml", "--seed", "0", "--smoke", "--results-dir", tmp])
            r = json.load(open(os.path.join(tmp, "raw", cfg, "seed_0.json")))
            assert r["metrics"]["clean"]["n_pairs"] == 5 and "norm2:allops" in r["metrics"]
        fake = make(os.path.join(tmp, "fake"))
        make(fake, seed=1, suffix="__rnd")
        sh([sys.executable, "scripts/analyze.py", "--results-dir", fake, "--n-boot", "300", "--setting", "random"])
        assert os.path.exists(os.path.join(fake, "analysis_random", "posthoc_pair_ranking.csv"))
        out = sh([sys.executable, "scripts/analyze.py", "--results-dir", fake, "--n-boot", "500"])
        assert os.path.exists(os.path.join(fake, "analysis", "posthoc_pair_ranking.csv"))
        import csv
        names = {r["condition"] for r in csv.DictReader(open(os.path.join(fake, "analysis", "metrics_long.csv")))}
        assert not any(n.endswith("__rnd") for n in names)
        for f in ("rq1_drops.csv", "rq2_transfer.csv", "rq3_normalization.csv", "summary.md", "rq1.tex", "fig_rq1_pair_correct.png"):
            assert os.path.exists(os.path.join(fake, "analysis", f)), f
    print("smoke test passed")




def test_pairing_rule():
    import json, tempfile
    from src.data.prepare import load_pairs
    r = lambda t, c, p="x": {"target": t, "commit_id": c, "project": p, "func": "int f(){return 0;}"}
    rows = [r(1, "a"), r(0, "a"), r(1, "b"), r(0, "c"), r(1, "d"), r(1, "d"), r(1, "e", "p"), r(0, "e", "q")]
    f = tempfile.mktemp(); open(f, "w").write("\n".join(json.dumps(x) for x in rows))
    rep = {}
    out = load_pairs(f, rep)
    assert len(out) == 4 and rep["commit_mismatch"] == 1 and rep["dropped"] == 2


if __name__ == "__main__":
    test_pipeline(); test_pairing_rule(); print("pairing test passed")
