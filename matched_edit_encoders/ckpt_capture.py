"""Capture trained weights, validation-AUC-best weights and environment metadata around the UNMODIFIED
src.models.encoder.train_predict. Nothing in the training function is edited: the model object returned by
AutoModelForSequenceClassification.from_pretrained is kept by reference (train_predict only `del`s its own name), and two
read-only observers are attached for the duration of the call:
  * sklearn.metrics.roc_auc_score is wrapped so each validation AUC is recorded (it does not change the value returned);
  * model.train is wrapped so that, at the start of epoch k+1 (= the weights at the end of epoch k, whose validation AUC was
    just computed), the weights are copied to CPU memory when that AUC is the best so far.
Neither observer touches the random state, the optimiser or the data. Used by both HPC packages."""
import contextlib, hashlib, io, json, os, platform, socket, subprocess, sys, time


def sha256_file(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


class Capture:
    def __init__(self, epochs):
        self.epochs = int(epochs)
        self.model = None
        self.aucs = []
        self.best = None          # dict(epoch, auc, state)
        self._seen = 0

    # ---- observers -------------------------------------------------------------------------------------------------
    def _snapshot_if_best(self, epoch, auc):
        if auc == auc and (self.best is None or auc > self.best["auc"]):
            self.best = {"epoch": epoch, "auc": auc,
                         "state": {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}}

    def _on_train_start(self):
        n = min(len(self.aucs), self.epochs)
        if n > self._seen:                      # validation of epoch n just finished; weights are those of epoch n
            self._seen = n
            self._snapshot_if_best(n, self.aucs[n - 1])

    def _attach(self, model):
        self.model = model
        orig_train = model.train

        def train(mode=True):
            r = orig_train(mode)
            if mode:
                self._on_train_start()
            return r
        model.train = train

    @contextlib.contextmanager
    def active(self):
        import sklearn.metrics as skm
        import transformers
        cls = transformers.AutoModelForSequenceClassification
        had_own = "from_pretrained" in cls.__dict__
        saved_own = cls.__dict__.get("from_pretrained")
        orig_fp = cls.from_pretrained
        orig_auc = skm.roc_auc_score

        def fp(*a, **k):
            m = orig_fp(*a, **k)
            self._attach(m)
            return m

        def auc(*a, **k):
            v = orig_auc(*a, **k)
            self.aucs.append(float(v))
            return v
        cls.from_pretrained = fp
        skm.roc_auc_score = auc
        try:
            yield self
        finally:
            skm.roc_auc_score = orig_auc
            if had_own:
                cls.from_pretrained = saved_own
            else:
                delattr(cls, "from_pretrained")

    # ---- after train_predict returned ----------------------------------------------------------------------------------
    def save(self, ckpt_dir):
        """Write final (last-epoch) weights as HF safetensors, and the validation-AUC-best epoch's state_dict if it is
        not the last epoch. Returns a metadata dict (epochs, AUCs, file hashes, consistency flags)."""
        import torch
        assert self.model is not None, "no model captured"
        n_ep = self.epochs
        last_auc = self.aucs[n_ep - 1] if len(self.aucs) >= n_ep else float("nan")
        if len(self.aucs) >= n_ep:
            self._snapshot_if_best(n_ep, last_auc)   # last epoch has no later train() call
        os.makedirs(ckpt_dir, exist_ok=True)
        final_dir = os.path.join(ckpt_dir, "final")
        self.model.save_pretrained(final_dir, safe_serialization=True)
        meta = {"epochs": n_ep, "valid_auc_by_epoch": self.aucs[:n_ep],
                "n_auc_calls": len(self.aucs),
                "auc_calls_consistent": len(self.aucs) in (n_ep, n_ep + 1),  # +1: train_predict re-scores validation after training
                "final_epoch": n_ep, "final_valid_auc": last_auc, "files": {}}
        for fn in sorted(os.listdir(final_dir)):
            meta["files"][f"final/{fn}"] = sha256_file(os.path.join(final_dir, fn))
        if self.best is not None:
            meta["best_valid_auc_epoch"] = self.best["epoch"]
            meta["best_valid_auc"] = self.best["auc"]
            if self.best["epoch"] != n_ep:
                bdir = os.path.join(ckpt_dir, "best_val")
                os.makedirs(bdir, exist_ok=True)
                p = os.path.join(bdir, f"state_dict_epoch{self.best['epoch']}.pt")
                torch.save(self.best["state"], p)
                meta["files"][f"best_val/{os.path.basename(p)}"] = sha256_file(p)
            else:
                meta["best_val_note"] = "best validation AUC is the last epoch; final/ is the best-validation checkpoint"
        with open(os.path.join(ckpt_dir, "checkpoint_meta.json"), "w") as f:
            json.dump(meta, f, indent=1)
        return meta


def _run(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=60).stdout.strip()
    except Exception as e:  # metadata only; never fail a run because of it
        return f"unavailable: {e!r}"


def write_env(path, root, extra=None, hash_files=()):
    """Write environment metadata (hardware, BLAS, threads, seeds' determinism flags, package versions, file hashes)."""
    from importlib import metadata
    env = {"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "host": socket.gethostname(), "python": sys.version,
           "platform": platform.platform(), "argv": sys.argv, "cwd": os.getcwd(),
           "slurm": {k: v for k, v in os.environ.items() if k.startswith("SLURM_")},
           "threads_env": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                                          "NUMEXPR_NUM_THREADS", "TOKENIZERS_PARALLELISM", "PYTORCH_CUDA_ALLOC_CONF",
                                                          "CUDA_VISIBLE_DEVICES", "HF_HUB_OFFLINE")},
           "cpu_affinity": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
           "lscpu": _run("lscpu"), "nvidia_smi": _run("nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv"),
           "memory": _run("free -g"), "disk": _run(f"df -h {root}"),
           "packages": sorted(f"{d.metadata['Name']}=={d.version}" for d in metadata.distributions()),
           "file_sha256": {}}
    try:
        import torch
        env["torch"] = {"version": torch.__version__, "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
                        "num_threads": torch.get_num_threads(), "num_interop_threads": torch.get_num_interop_threads(),
                        "cudnn_deterministic": torch.backends.cudnn.deterministic, "cudnn_benchmark": torch.backends.cudnn.benchmark,
                        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
                        "parallel_info": torch.__config__.parallel_info(),
                        "devices": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())] if torch.cuda.is_available() else []}
    except Exception as e:
        env["torch"] = f"unavailable: {e!r}"
    try:
        import numpy as np
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            np.show_config()
        env["numpy_config"] = buf.getvalue()
    except Exception as e:
        env["numpy_config"] = f"unavailable: {e!r}"
    for p in hash_files:
        fp = p if os.path.isabs(p) else os.path.join(root, p)
        env["file_sha256"][p] = sha256_file(fp) if os.path.exists(fp) else None
    if extra:
        env.update(extra)
    with open(path, "w") as f:
        json.dump(env, f, indent=1)
    return env
