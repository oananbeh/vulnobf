"""Pure-Python test of the windowing used by the v2 encoder (no torch needed)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import types

# stub torch-free import: encoder imports torch lazily, so the module imports cleanly
from src.models.encoder import chunk_ids, _encode_all, _pair_rank_share


class FakeTok:
    def __call__(self, texts, add_special_tokens=False, truncation=False, padding=False):
        return {"input_ids": [[ord(c) for c in t] for t in texts]}

    def build_inputs_with_special_tokens(self, ids):
        return [0] + ids + [2]


def test_chunk_ids():
    assert chunk_ids([], 4, 3) == ([[]], False)
    assert chunk_ids(list(range(4)), 4, 3) == ([[0, 1, 2, 3]], False)
    w, t = chunk_ids(list(range(10)), 4, 3)
    assert w == [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9]] and t is False
    w, t = chunk_ids(list(range(13)), 4, 3)
    assert len(w) == 3 and t is True and w[-1] == [8, 9, 10, 11]
    w, t = chunk_ids(list(range(9)), 4, 1)   # head mode
    assert w == [[0, 1, 2, 3]] and t is True


def test_encode_all():
    out, tr = _encode_all(FakeTok(), ["a" * 5, "b" * 20, "c" * 100], 12, 2)   # width 10
    assert [len(w) for w in out] == [1, 2, 2]
    assert tr == [False, False, True]
    assert all(len(x) <= 12 for ws in out for x in ws)
    assert out[0][0][0] == 0 and out[0][0][-1] == 2


def test_rank_share():
    y = [1, 0, 1, 0, 1, 0]
    s = [0.9, 0.1, 0.2, 0.8, 0.5, 0.5]
    assert abs(_pair_rank_share(y, s, [1, 1, 2, 2, 3, 3], ["vuln", "patched"] * 3) - 0.5) < 1e-9


if __name__ == "__main__":
    test_chunk_ids(); test_encode_all(); test_rank_share(); print("ok")
