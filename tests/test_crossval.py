"""Cross validation: every train and val source is left out once, the test sources never appear, the folds do not change."""
import json

import numpy as np
import pytest

from src.charting.common import crossval as V
from tests.test_train_smoke import PIPES, small


def test_folds():
    tv = np.random.default_rng(1).permutation(1000)[:800]
    f = V.folds(tv)
    assert len(f) == 8 and {len(x) for x in f} == {100} and np.array_equal(np.sort(np.concatenate(f)), np.sort(tv))
    g = V.folds(np.sort(tv)[::-1])                                    # the order of the sources does not matter
    assert all(np.array_equal(a, b) for a, b in zip(f, g))


def test_crossval(tmp_path, monkeypatch):
    cfg, X, mask, pos, split = small(*PIPES[0], steps=40)
    mask[0] = False
    cfg["calib"].update(frac=0.2, draws=2, net=dict(width=16, iters=50))
    W = X.shape[1]
    data = dict(X=X, mask=mask, pos=pos, split=split, cols=np.arange(W), scale=None)
    seen = []
    real = V.train.fit
    monkeypatch.setattr(V.train, "fit", lambda c, x, m, p, s, *a, **k: seen.append(s) or real(c, x, m, p, s, *a, **k))
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    (tmp_path / "calibration.json").write_text(json.dumps(dict(net=dict(width=8, iters=30))))
    c = V.run_config(tmp_path)
    assert c["calib"]["net"] == dict(width=8, iters=30) and c["train"]["steps"] == 40
    for k in range(3):
        assert V.collect(tmp_path, 3, c) is None
        V.one_fold(c, data, k, tmp_path, 3, "cpu")
    m = V.collect(tmp_path, 3, c)
    tv = np.r_[split["train"], split["val"]]
    z = np.load(tmp_path / "cv.npz")
    assert np.array_equal(z["ids"], np.sort(tv[mask[tv].any(1)])) and z["e3d"].shape == (2, len(z["ids"])) and m["n"] == len(z["ids"])
    for s in seen:
        assert not np.intersect1d(s["train"], s["val"]).size and np.array_equal(np.union1d(s["train"], s["val"]), np.sort(tv))
    assert len(m["fold_median"]) == 3 and np.isfinite([m["median"], m["p90"], m["fold_std"]]).all()


def test_fold_stop_and_go_on(tmp_path, monkeypatch):
    """A fold stopped by the time limit goes on from its save, with the same errors as a fold never stopped."""
    cfg, X, mask, pos, split = small(*PIPES[0], steps=40)
    cfg["calib"].update(frac=0.2, draws=2, net=dict(width=16, iters=50))
    data = dict(X=X, mask=mask, pos=pos, split=split, cols=np.arange(X.shape[1]), scale=None)
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir(), b.mkdir()
    V.one_fold(cfg, data, 1, a, 3, "cpu")
    real = V.train.Resume
    monkeypatch.setattr(V.train, "Resume", type("Stopped", (real,), {"__init__": lambda self, path, every: real.__init__(self, path, every, stop_at=17)}))
    with pytest.raises(real.Stop):
        V.one_fold(cfg, data, 1, b, 3, "cpu")
    assert (b / "fold_1_resume.pt").exists() and not (b / "fold_1.npz").exists()
    monkeypatch.setattr(V.train, "Resume", real)
    V.one_fold(cfg, data, 1, b, 3, "cpu")
    assert "resumed at step 17" in (b / "fold_1.log").read_text() and not (b / "fold_1_resume.pt").exists()
    assert np.array_equal(np.load(a / "fold_1.npz")["e3d"], np.load(b / "fold_1.npz")["e3d"])
