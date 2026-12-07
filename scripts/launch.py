"""Run every (condition, seed) job that has no result file yet, one job per GPU at a time.
Env: GPUS="0,1,2,3" (default all visible), SHARD="i/N" splits the job list over N nodes (0-based i), ONLY="regex"."""
import itertools, os, queue, re, subprocess, sys, threading
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.utils.common import ROOT, load_config

smoke = "--smoke" in sys.argv
res = os.path.join(ROOT, "results_smoke" if smoke else "results")
cfgs = sorted(f for f in os.listdir(os.path.join(ROOT, "configs")) if f.endswith(".yaml") and f != "base.yaml")
only = re.compile(os.environ.get("ONLY", ".*"))
jobs = []
for f in cfgs:
    cfg = load_config(os.path.join(ROOT, "configs", f))
    if not only.search(cfg["condition"]):
        continue
    for s in cfg["seeds"]:
        if not os.path.exists(os.path.join(res, "raw", cfg["condition"], f"seed_{s}.json")):
            jobs.append((f, s, cfg["detector"]))
i, n = map(int, os.environ.get("SHARD", "0/1").split("/"))
jobs = [j for k, j in enumerate(jobs) if k % n == i]
gpus = os.environ.get("GPUS")
if gpus is None:
    try:
        import torch
        gpus = ",".join(str(g) for g in range(torch.cuda.device_count())) or "cpu"
    except ImportError:
        gpus = "cpu"
gpus = gpus.split(",")
print(f"{len(jobs)} jobs pending on devices {gpus}", flush=True)
q = queue.Queue()
for j in jobs:
    q.put(j)
fails = []


def worker(g):
    while True:
        try:
            f, s, det = q.get_nowait()
        except queue.Empty:
            return
        dev = "cpu" if g == "cpu" else f"cuda:{g}"
        cmd = [sys.executable, os.path.join(ROOT, "scripts", "run_one.py"), "--config",
               os.path.join(ROOT, "configs", f), "--seed", str(s), "--device", dev] + (["--smoke"] if smoke else [])
        r = subprocess.run(cmd)
        if r.returncode != 0:
            fails.append((f, s))


threads = [threading.Thread(target=worker, args=(g,)) for g in gpus]
[t.start() for t in threads]
[t.join() for t in threads]
print(f"finished; {len(fails)} failed jobs: {fails}")
sys.exit(1 if fails else 0)
