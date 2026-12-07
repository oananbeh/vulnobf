"""Logic test for ckpt_capture with fake torch / transformers / sklearn (no GPU, no network). Mirrors the call pattern of
src.models.encoder.train_predict: from_pretrained(...).to(device); per epoch model.train(), update weights, model.eval(),
`from sklearn.metrics import roc_auc_score` (imported inside the function) and one more validation AUC call after the loop.
Run: python matched_edit_encoders/test_ckpt_capture.py"""
import json, os, pickle, sys, tempfile, types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


class T:  # fake tensor
    def __init__(self, v): self.v = v
    def detach(self): return self
    def cpu(self): return self
    def clone(self): return T(self.v)


class FakeModel:
    def __init__(self): self.w = 0; self.training = False
    def to(self, d): return self
    def train(self, mode=True): self.training = mode; return self
    def eval(self): return self.train(False)          # nn.Module.eval() calls self.train(False)
    def state_dict(self): return {"w": T(self.w)}
    def save_pretrained(self, d, safe_serialization=True):
        os.makedirs(d, exist_ok=True); open(os.path.join(d, "model.safetensors"), "w").write(f"w={self.w}")


class Auto:
    @classmethod
    def from_pretrained(cls, *a, **k): return FakeModel()


def install_fakes():
    tr = types.ModuleType("transformers"); tr.AutoModelForSequenceClassification = Auto
    sk = types.ModuleType("sklearn"); skm = types.ModuleType("sklearn.metrics"); skm.roc_auc_score = lambda y, s: s; sk.metrics = skm
    th = types.ModuleType("torch"); th.save = lambda obj, p: pickle.dump(obj, open(p, "wb"))
    sys.modules.update({"transformers": tr, "sklearn": sk, "sklearn.metrics": skm, "torch": th})


def fake_train_predict(aucs_by_epoch):
    m = Auto.from_pretrained("x", revision="r").to("cpu")
    for e, auc in enumerate(aucs_by_epoch):
        m.train()                       # start of epoch e+1
        m.w = e + 1                     # "training"
        from sklearn.metrics import roc_auc_score
        m.eval(); roc_auc_score([0, 1], auc)
    from sklearn.metrics import roc_auc_score
    roc_auc_score([0, 1], aucs_by_epoch[-1])   # train_predict re-scores validation after the loop
    del m


def run(aucs, expect_best_epoch, expect_best_file):
    from ckpt_capture import Capture
    import transformers, sklearn.metrics as skm
    orig_fp, orig_auc = Auto.__dict__["from_pretrained"], skm.roc_auc_score
    cap = Capture(len(aucs))
    with cap.active():
        fake_train_predict(aucs)
    assert Auto.__dict__["from_pretrained"] is orig_fp and skm.roc_auc_score is orig_auc, "patches not restored"
    d = tempfile.mkdtemp(); meta = cap.save(d)
    assert meta["auc_calls_consistent"] and len(meta["valid_auc_by_epoch"]) == len(aucs), meta
    assert meta["best_valid_auc_epoch"] == expect_best_epoch, meta
    assert open(os.path.join(d, "final", "model.safetensors")).read() == f"w={len(aucs)}", "final weights must be the last epoch"
    bfile = os.path.join(d, "best_val", f"state_dict_epoch{expect_best_epoch}.pt")
    if expect_best_file:
        assert pickle.load(open(bfile, "rb"))["w"].v == expect_best_epoch, "best_val weights must be those of the best epoch"
    else:
        assert not os.path.exists(os.path.join(d, "best_val")) and "best_val_note" in meta
    print("ok", aucs, "-> best epoch", expect_best_epoch)


if __name__ == "__main__":
    install_fakes()
    run([0.50, 0.55, 0.60, 0.58, 0.57], 3, True)     # best in the middle
    run([0.50, 0.52, 0.53, 0.54, 0.56], 5, False)    # best is the last epoch
    run([0.60, 0.55, 0.50, 0.49, 0.48], 1, True)     # best is the first epoch
    run([0.5, 0.5, 0.5], 1, True)                    # ties keep the earliest
    print("all capture tests passed")
