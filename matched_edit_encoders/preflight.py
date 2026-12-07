"""Pre-flight check for both HPC packages. Run from the repository root on a GPU node (or the login node with --no-gpu):
  python matched_edit_encoders/preflight.py [--no-gpu] [--stored-raw PATH/TO/extracted/raw]
Checks: pinned package versions (requirements.txt), GPU and memory, processed data files (row counts, sha256 prefix against the
working copy the analysis was done on), pinned revisions, offline resolution of both encoders (config, tokenizer, weights), free
disk space, write permission, and that the processed test order matches the stored predictions. Exit code 1 on any FAIL; WARN does not
fail. Writes preflight_report_<task or job id>.json next to the script."""
import argparse, hashlib, json, os, shutil, sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
PINS = {"torch": "2.4.1", "transformers": "4.44.2", "scikit-learn": "1.5.2", "scipy": "1.14.1", "numpy": "1.26.4",
        "pandas": "2.2.2", "huggingface_hub": "0.24.6", "PyYAML": "6.0.2"}
EXPECT_ROWS = {"train": 7568, "valid": 960, "test": 870}
EXPECT_SHA16 = {"train": "202d9d06fdfba72b", "valid": "64d77ca1f6e82c37", "test": "b1165995fd2379c1"}   # working copy, 2026-10-14
MODELS = ["microsoft/codebert-base", "microsoft/unixcoder-base"]
rep = []


def add(level, name, detail=""):
    rep.append({"level": level, "check": name, "detail": detail}); print(f"{level:5s} {name} {detail}")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--no-gpu", action="store_true"); ap.add_argument("--stored-raw")
    ap.add_argument("--min-free-gb", type=float, default=25.0)
    a = ap.parse_args()
    from importlib import metadata
    for k, v in PINS.items():
        try:
            got = metadata.version(k).split("+")[0]
            add("OK" if got == v else "FAIL", f"package {k}", f"{got} (pinned {v})")
        except Exception:
            add("FAIL", f"package {k}", "not installed")
    add("OK" if sys.version_info[:2] == (3, 11) else "WARN", "python", sys.version.split()[0] + " (original runs: 3.11.13)")
    if not a.no_gpu:
        try:
            import torch
            if not torch.cuda.is_available():
                add("FAIL", "gpu", "torch.cuda.is_available() is False")
            else:
                p = torch.cuda.get_device_properties(0)
                gb = p.total_memory / 2 ** 30
                add("OK" if gb >= 15 else "FAIL", "gpu", f"{p.name} {gb:.1f} GiB, {torch.cuda.device_count()} visible")
                x = torch.randn(1024, 1024, device="cuda", dtype=torch.float16); (x @ x).sum().item()
                add("OK", "gpu fp16 matmul")
        except Exception as e:
            add("FAIL", "gpu", repr(e))
    for s, n in EXPECT_ROWS.items():
        p = os.path.join(ROOT, "data/processed", f"{s}.jsonl")
        if not os.path.exists(p):
            add("FAIL", f"data/processed/{s}.jsonl", "missing: run bash scripts/prepare_data.sh"); continue
        rows = sum(1 for _ in open(p))
        add("OK" if rows == n else "FAIL", f"{s}.jsonl rows", f"{rows} (expected {n})")
        h = hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]
        add("OK" if h == EXPECT_SHA16[s] else "WARN", f"{s}.jsonl sha256[:16]", f"{h} (working copy {EXPECT_SHA16[s]}); a mismatch means the data were rebuilt differently: record it, do not ignore it")
    lock = os.path.join(ROOT, "results/revisions.lock.json")
    revs = json.load(open(lock)) if os.path.exists(lock) else {}
    add("OK" if revs else "FAIL", "results/revisions.lock.json", f"{len(revs)} pins")
    if True:
        try:
            os.environ["HF_HUB_OFFLINE"] = "1"
            from transformers import AutoConfig, AutoTokenizer
            from huggingface_hub import try_to_load_from_cache
            for m in MODELS:
                rev = revs.get(f"model:{m}")
                AutoConfig.from_pretrained(m, revision=rev); tok = AutoTokenizer.from_pretrained(m, revision=rev)
                w = [try_to_load_from_cache(m, fn, revision=rev) for fn in ("pytorch_model.bin", "model.safetensors")]
                ok = any(isinstance(x, str) for x in w)
                add("OK" if ok else "FAIL", f"offline weights {m}@{str(rev)[:8]}", f"tokenizer {type(tok).__name__} vocab {tok.vocab_size}; weights cached={ok}")
        except Exception as e:
            add("FAIL", "offline model resolution (HF_HUB_OFFLINE=1)", repr(e)[:300])
    free = shutil.disk_usage(ROOT).free / 2 ** 30
    add("OK" if free >= a.min_free_gb else "FAIL", "free disk", f"{free:.0f} GiB (need about {a.min_free_gb:.0f}: ~5 GiB matched + ~4 GiB pilot checkpoints + logs)")
    for d in ("matched_edit_encoders", "encoder_training_pilot"):
        add("OK" if os.access(os.path.join(ROOT, d), os.W_OK) else "FAIL", f"writable {d}")
    if a.stored_raw:
        try:
            from src.utils.common import read_jsonl
            test = read_jsonl(os.path.join(ROOT, "data/processed/test.jsonl"))
            for name in ("codebert__T0__v2", "unixcoder__T0__v2"):
                f = os.path.join(a.stored_raw, name, "seed_0_predictions.jsonl")
                ids = [(r["pair_id"], r["role"]) for r in map(json.loads, open(f)) if r["cond"] == "clean"]
                same = ids == [(r["pair_id"], r["role"]) for r in test]
                add("OK" if same else "FAIL", f"test order matches stored predictions ({name})")
        except Exception as e:
            add("FAIL", "stored order check", repr(e)[:200])
    tag = os.environ.get("SLURM_ARRAY_TASK_ID") or os.environ.get("SLURM_JOB_ID") or "local"
    json.dump(rep, open(os.path.join(os.path.dirname(__file__), f"preflight_report_{tag}.json"), "w"), indent=1)
    nf = sum(r["level"] == "FAIL" for r in rep)
    print(f"\n{nf} FAIL, {sum(r['level'] == 'WARN' for r in rep)} WARN")
    sys.exit(1 if nf else 0)


if __name__ == "__main__":
    main()
