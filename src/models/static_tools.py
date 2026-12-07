"""Rule-based static analysers used as detectors: flawfinder (lexical rules) and cppcheck (parser-based checks).
A function is flagged when the tool reports at least one finding that counts (see FLAG_RULES). The score is a
non-negative finding weight, so AUC is defined; ties are common and are reported as such by the analysis."""
import csv
import hashlib
import io
import os
import shutil
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor

# cppcheck ids that signal a parse or configuration problem, not a weakness: ignored.
CPPCHECK_IGNORED = {"syntaxError", "unknownMacro", "missingInclude", "missingIncludeSystem", "cppcheckError",
                    "internalAstError", "unmatchedSuppression", "toomanyconfigs", "noValidConfiguration"}


def _flawfinder(code, minlevel):
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "f.c")
        with open(p, "w") as f:
            f.write(code)
        r = subprocess.run(["flawfinder", "--csv", "--quiet", "--dataonly", f"--minlevel={minlevel}", p],
                           capture_output=True, text=True, timeout=60)
    score, n = 0.0, 0
    for row in csv.DictReader(io.StringIO(r.stdout)):
        try:
            score += float(row["Level"])
            n += 1
        except (KeyError, ValueError, TypeError):
            continue
    return score, n


def _cppcheck(code, enable):
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "f.c")
        with open(p, "w") as f:
            f.write(code)
        r = subprocess.run(["cppcheck", f"--enable={enable}", "--template={severity}|{id}", "--quiet",
                            "--suppress=missingInclude", "--suppress=missingIncludeSystem", "--language=c", p],
                           capture_output=True, text=True, timeout=120)
    n = 0
    for line in r.stderr.splitlines():
        if "|" not in line:
            continue
        sev, ident = line.split("|", 1)
        if ident.strip() in CPPCHECK_IGNORED or sev.strip() in ("information", "debug"):
            continue
        n += 1
    return float(n), n


def _run(args):
    tool, code, opt = args
    try:
        return _flawfinder(code, opt) if tool == "flawfinder" else _cppcheck(code, opt)
    except subprocess.TimeoutExpired:
        return 0.0, 0


def available(tool):
    return shutil.which(tool) is not None


def tool_version(tool):
    try:
        return subprocess.run([tool, "--version"], capture_output=True, text=True).stdout.strip()
    except OSError:
        return None


def score_texts(cfg, test_texts, log, runner=_run, workers=None):
    """Returns {cond: (pred, score)}. Identical texts are analysed once."""
    tool = cfg["static"]["tool"]
    opt = cfg["static"].get("minlevel", 1) if tool == "flawfinder" else cfg["static"].get("enable", "warning,portability")
    if runner is _run and not available(tool):
        raise RuntimeError(f"{tool} not found on PATH")
    uniq = {}
    for texts in test_texts.values():
        for t in texts:
            uniq.setdefault(hashlib.sha1(t.encode()).hexdigest(), t)
    keys = list(uniq)
    log(f"{tool}: {len(keys)} unique texts over {sum(len(v) for v in test_texts.values())} evaluations")
    workers = workers or int(os.environ.get("STATIC_WORKERS", os.cpu_count() or 1))
    jobs = [(tool, uniq[k], opt) for k in keys]
    if workers > 1:
        with ProcessPoolExecutor(workers) as ex:
            res = list(ex.map(runner, jobs, chunksize=16))
    else:
        res = [runner(j) for j in jobs]
    by_key = dict(zip(keys, res))
    out = {}
    for cond, texts in test_texts.items():
        r = [by_key[hashlib.sha1(t.encode()).hexdigest()] for t in texts]
        out[cond] = (__import__("numpy").array([1 if n > 0 else 0 for _, n in r]),
                     __import__("numpy").array([s for s, _ in r]))
    return out
