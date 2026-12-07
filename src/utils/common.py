import hashlib
import json
import os
import platform
import random
import sys
import time
from importlib import metadata

import yaml

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

OPS = ["rename", "strenc", "deadcode", "opaque", "flatten"]
TEST_CONDS = ["clean"] + OPS + ["allops"]
NORM_CONDS = [f"norm{lvl}:{c}" for lvl in (1, 2) for c in TEST_CONDS]
ALL_EVAL_CONDS = TEST_CONDS + NORM_CONDS


def seed_everything(seed: int):
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def load_yaml(path):
    with open(path) as f:
        return yaml.safe_load(f)


def deep_merge(a, b):
    out = dict(a)
    for k, v in b.items():
        out[k] = deep_merge(out[k], v) if k in out and isinstance(out[k], dict) and isinstance(v, dict) else v
    return out


def load_config(cond_path):
    base = load_yaml(os.path.join(ROOT, "configs", "base.yaml"))
    return deep_merge(base, load_yaml(cond_path))


def config_hash(cfg) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:16]


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def write_jsonl(path, rows):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def revisions():
    p = os.path.join(ROOT, "configs", "revisions.lock.json")
    return json.load(open(p)) if os.path.exists(p) else {}


def package_versions():
    out = {"python": sys.version.split()[0], "platform": platform.platform()}
    for p in ["torch", "transformers", "scikit-learn", "scipy", "numpy", "pandas", "bitsandbytes", "accelerate",
              "huggingface_hub", "PyYAML"]:
        try:
            out[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            out[p] = None
    return out


def hardware():
    info = {"cpu_count": os.cpu_count()}
    try:
        import torch
        info["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            info["gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    except ImportError:
        info["cuda_available"] = False
    return info


class Timer:
    def __enter__(self):
        self.t = time.time()
        return self

    def __exit__(self, *a):
        self.elapsed = time.time() - self.t
