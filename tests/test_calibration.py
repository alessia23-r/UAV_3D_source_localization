"""Small calibration network: the networks trained together are those of mini_net, the choice uses only the known sources."""
import json

import numpy as np
import pytest

from src.charting.common import calib_tuning as C
from src.charting.common.calibrate import NET, calibrate, known_sources, mini_net


def chart(S=300, seed=0):
    g = np.random.default_rng(seed)
    pos = g.random((S, 3)) * [100, 80, 5]
    Z = np.tanh((pos / [50, 40, 5] - 1) @ g.standard_normal((3, 32))) + 0.02 * g.standard_normal((S, 32))
    return Z.astype(np.float32), pos


def test_together_or_one_at_a_time():
    Z, pos = chart()
    sets = [(Z[:40], pos[:40], Z[200:]), (Z[40:73], pos[40:73], Z[210:])]              # different sizes
    lr, wd = [1e-3, 3e-3], [1e-4, 1e-2]
    P = C.many_nets(sets, 48, lr, wd, (30, 80), [0, 5])
    for it in (30, 80):
        for s, (a, b, q) in enumerate(sets):
            for c in range(2):
                y = mini_net(a, b, q, iters=it, seed=[0, 5][s], width=48, lr=lr[c], wd=wd[c])
                np.testing.assert_allclose(P[it][s][c], y, atol=0.02)


def test_usual_network_is_the_default():
    Z, pos = chart()
    tr, has, q = np.arange(200), np.ones(300, bool), np.arange(200, 300)
    a = calibrate(Z, pos, tr, has, q, 0.2, 2)[0]
    assert np.array_equal(a, calibrate(Z, pos, tr, has, q, 0.2, 2, net=NET)[0])
    assert not np.array_equal(a, calibrate(Z, pos, tr, has, q, 0.2, 2, net=dict(width=32))[0])


@pytest.fixture
def run(tmp_path, monkeypatch):
    Z, pos = chart()
    split = dict(train=np.arange(200), val=np.arange(200, 240), test=np.arange(240, 300))
    mask = np.ones((300, 6), bool)
    mask[[3, 7]] = False
    monkeypatch.setattr(C, "load_received", lambda sc: dict(pos=pos, mask=mask, split=split, W=6))
    (tmp_path / "config.json").write_text(json.dumps(dict(scenario="x", eval_set="val", calib=dict(frac=0.2, draws=2))))
    np.savez(tmp_path / "chart.npz", Z=Z)
    np.savez(tmp_path / "errors.npz", ids=split["val"], keep=np.arange(4))
    return tmp_path, Z, pos, split, mask


RULES = dict(folds=4, grid=dict(width=[16, 64], wd=[1e-4], lr=[3e-3], iters=[20, 200]))


def test_tune(run):
    folder, *_ = run
    C.tune(folder, RULES)
    r = json.loads((folder / "calibration.json").read_text())
    assert len(r["table"]) == 4 and r["cv"] == min(t["cv"] for t in r["table"]) and r["n_known"] == 40
    assert r["net"]["iters"] == 200 and r["ci"][0] <= r["diff"] <= r["ci"][1]
    assert np.load(folder / "calibration.npz")["e3d"].shape == (2, 40)


def test_choice_without_val_and_test(run):
    """Other positions and charts outside the known sources: the same scores."""
    _, Z, pos, split, mask = run
    known = known_sources(split["train"], mask.any(1), 0.2, 2)
    assert not np.isin([3, 7], np.concatenate(known)).any()
    a = C.scores(Z, pos, known, RULES["grid"], 4)
    out = np.setdiff1d(np.arange(300), np.concatenate(known))
    Z2, pos2 = Z.copy(), pos.copy()
    Z2[out], pos2[out] = np.nan, np.nan
    assert a == C.scores(Z2, pos2, known, RULES["grid"], 4)
