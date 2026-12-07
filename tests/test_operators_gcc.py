"""Differential test: original and transformed C functions must print identical output when compiled and run."""
import os, subprocess, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from c_cases import CASES, HEADER
from src.obf.operators import OPS, apply_op, normalize, check_preserved

CC = os.environ.get("CC", "gcc")


def run_variant(name, func_src, harness, tag, tmp):
    path = os.path.join(tmp, f"{name}_{tag}.c")
    exe = os.path.join(tmp, f"{name}_{tag}")
    with open(path, "w") as f:
        f.write(HEADER + func_src + "\n" + harness + "\n")
    c = subprocess.run([CC, "-w", "-O0", "-std=gnu11", path, "-o", exe], capture_output=True, text=True)
    if c.returncode != 0:
        return None, c.stderr[:800]
    r = subprocess.run([exe], capture_output=True, text=True, timeout=20)
    return r.stdout, None


def test_all(seeds=(0, 1, 2)):
    failures, n = [], 0
    with tempfile.TemporaryDirectory() as tmp:
        for name, (func, harness) in CASES.items():
            base, err = run_variant(name, func, harness, "orig", tmp)
            assert base is not None, f"original {name} does not compile: {err}"
            for seed in seeds:
                for op in OPS + ["allops"]:
                    obf = apply_op(func, op, f"{name}", seed)
                    pres = check_preserved(func, obf, op)
                    variants = {f"{op}": obf}
                    if op == "allops":
                        variants["N1"] = normalize(obf, 1)
                        variants["N2"] = normalize(obf, 2)
                    for vname, src in variants.items():
                        n += 1
                        out, err = run_variant(name, src, harness, f"{vname}_{seed}", tmp)
                        if out is None:
                            failures.append((name, seed, vname, "compile", err))
                        elif out != base:
                            failures.append((name, seed, vname, "output-differs", out[:80]))
                        elif not pres["ok"] and vname == op:
                            failures.append((name, seed, vname, "check_preserved-false-negative", pres))
        # clean normalization must also preserve behaviour
        for name, (func, harness) in CASES.items():
            base, _ = run_variant(name, func, harness, "orig2", tmp)
            for lvl in (1, 2):
                n += 1
                out, err = run_variant(name, normalize(func, lvl), harness, f"cleanN{lvl}", tmp)
                if out != base:
                    failures.append((name, 0, f"N{lvl}(clean)", "compile" if out is None else "output-differs", err))
    return failures, n


if __name__ == "__main__":
    fails, n = test_all()
    print(f"{n} variants tested, {len(fails)} failures")
    for f in fails[:20]:
        print(f)
    sys.exit(1 if fails else 0)
