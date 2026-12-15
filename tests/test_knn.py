"""kNN fingerprinting: the same neighbours as a plain numpy search, the known sources of the charting calibration, the fixed
K for the results, the k chosen on the val sources kept as a reference and used again on the test sources, the files."""
import json

import numpy as np
import pandas as pd
import pytest

from src.charting.common import knn, train
from src.charting.common.calibrate import known_sources
from test_train_smoke import small


def fake(monkeypatch, pipeline="feat", D=256 + 16 * 8):
    _, X, mask, pos, split = small(pipeline, D)
    split = dict(split, trainval=np.sort(np.r_[split["train"], split["val"]]))

    def load(scenario, cfg):
        sp = dict(split, train=split["trainval"]) if cfg["eval_set"] == "test" else split
        return dict(X=X, mask=mask, pos=pos, split=sp, keep=np.arange(X.shape[1]), cols=np.arange(X.shape[1]), scale=None)

    monkeypatch.setattr(train, "load", load)
    return X, mask, pos, split


def test_same_as_numpy(monkeypatch):
    X, mask, pos, split = fake(monkeypatch)
    d = train.load("x", dict(eval_set="val"))
    has = mask.any(1)
    q, base = split["val"][has[split["val"]]], np.sort(split["train"][has[split["train"]]])
    D = knn.distances(d, q, base, "cpu").numpy()
    mu, sd = train.standardise(X, mask, split["train"], np.arange(X.shape[1]))
    F = ((X - mu) / sd) * mask[..., None]
    F = F.astype(np.float16).astype(np.float32).reshape(len(X), -1)
    ref = ((F[q, None] - F[None, base]) ** 2).sum(2)
    assert np.allclose(D, ref, rtol=1e-4, atol=1e-2)
    kn = known_sources(split["train"], has, 0.2, 1)[0]
    P = knn.localize(__import__("torch").from_numpy(D), base, pos, kn, 3)
    col = np.searchsorted(base, kn)
    near = np.argsort(ref[:, col], axis=1)[:, :3]
    assert np.allclose(P, pos[kn[near]].mean(1))


def test_val_then_test(tmp_path, monkeypatch):
    _, mask, pos, split = fake(monkeypatch)
    with pytest.raises(SystemExit):
        knn.run("x", "lawn20x20", "feat", test=True, out=tmp_path)    # k comes from the val sources
    m = knn.run("x", "lawn20x20", "feat", out=tmp_path)
    f = tmp_path / "x" / "lawn20x20" / "feat"
    assert list(m["frac"]) == list(knn.FRACS)
    choice = json.loads((f / "choice.json").read_text())
    g = pd.read_csv(f / "val_grid.csv")
    for frac in knn.FRACS:                                             # the chosen k is the best median on the val sources
        r = g[g.frac == frac]
        assert choice[f"{frac:g}"] == int(r.loc[r["median"].idxmin(), "k"])
    assert list(pd.read_csv(f / "metrics_val_kval.csv")["k"]) == [choice[f"{x:g}"] for x in knn.FRACS]
    v = pd.read_csv(f / "metrics_val.csv")                             # the results use K
    assert (v["k"] == np.minimum(knn.K, v["known"])).all() and np.allclose(v["median"], [g[(g.frac == x) & (g.k == k)]["median"].item() for x, k in zip(knn.FRACS, v["k"])])
    z = np.load(f / "eval_val_f0.05.npz")
    assert z["e3d"].shape[0] == knn.DRAWS and np.array_equal(z["ids"], np.sort(z["ids"]))
    knn.run("x", "lawn20x20", "feat", test=True, out=tmp_path)
    assert list(pd.read_csv(f / "metrics_test.csv")["k"]) == list(v["k"])
    t = pd.read_csv(f / "metrics_test_kval.csv")
    assert list(t["k"]) == [choice[f"{x:g}"] for x in knn.FRACS]
    assert np.load(f / "eval_test_f1.npz")["e3d"].shape[1] > 0 and (f / "eval_test_kval_f1.npz").exists()
    c = np.load(f / "eval_val_centroid_f0.05.npz")                     # every source at the mean of the known sources
    kn = knn.known(split["train"], mask.any(1), 0.05)
    assert np.allclose(c["e3d"][0], np.linalg.norm(pos[c["ids"]] - pos[kn[0]].mean(0), axis=1))
    assert len(pd.read_csv(f / "metrics_val_centroid.csv")) == len(knn.FRACS) and (f / "metrics_test_centroid.csv").exists()


def test_known_are_those_of_the_charting():
    rng = np.random.default_rng(1)
    tr = np.sort(rng.choice(1000, 600, replace=False))
    has = rng.uniform(size=1000) > 0.1
    for a, b in zip(knn.known(tr, has, 0.05), known_sources(tr, has, 0.05, knn.DRAWS)):
        assert np.array_equal(a, b)
    allk = knn.known(tr, has, 1.0)
    assert all(np.array_equal(x, tr[has[tr]]) for x in allk)
