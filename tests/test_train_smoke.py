"""A short run on a synthetic scenario: the whole chain (standardisation, triplets, network, loss,
calibration, errors) runs and the chart learns something (error below the size of the area)."""
import copy

import numpy as np

from src.charting.train import DEFAULT, fit, evaluate


def test_fit_and_evaluate():
    rng = np.random.default_rng(0)
    S, W, D = 300, 8, 2 * 16 * 8
    pos = np.c_[rng.uniform(0, 100, (S, 2)), rng.uniform(0, 5, S)]
    q = np.c_[rng.uniform(0, 100, (W, 2)), np.full(W, 20.0)]
    dist = np.linalg.norm(pos[:, None] - q[None], axis=2)                   # (S, W)
    X = (np.cos(dist[..., None] * rng.uniform(0.02, 0.2, D)[None, None]) + 0.01 * rng.standard_normal((S, W, D))).astype(np.float32)
    mask = rng.uniform(size=(S, W)) > 0.2
    perm = rng.permutation(S)
    split = dict(train=np.sort(perm[:200]), val=np.sort(perm[200:250]), test=np.sort(perm[250:]))
    cfg = copy.deepcopy(DEFAULT)
    cfg["model"].update(size="S")
    cfg["train"].update(steps=150, batch=64)
    cfg["calib"].update(frac=0.2, draws=1)
    cfg["triplets"].update(k=5)
    Z, net, info = fit(cfg, X, mask, pos, split, log=lambda *a: None, device="cpu")
    assert Z.shape == (S, 32) and np.isfinite(Z).all()
    met, err = evaluate(Z, pos, split, mask, cfg, device="cpu")
    assert met["n"] == len(err["ids"]) and met["median"] < 40
