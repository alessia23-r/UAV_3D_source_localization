"""Supervised reference: the network gives the positions, no calibration, a trial of the tuning and the cross validation work."""
import json

import numpy as np
import optuna
import pytest
import torch

from src.charting.common import crossval as V
from src.charting.common import tuning as T
from src.charting.common import train
from src.charting.common.supervised import Sources
from src.charting.common.tuning import merge
from tests.test_train_smoke import PIPES, small
from tests.test_trial import setup


@pytest.mark.parametrize("pipeline,D", PIPES)
def test_learns_the_positions(pipeline, D, monkeypatch):
    cfg, X, mask, pos, split = small(pipeline, D)
    cfg["method"] = "supervised"
    pos = pos + [5000.0, -3000.0, 100.0]                              # far from the origin, as real coordinates
    monkeypatch.setattr(train, "calibrate", None)                     # it would fail if somebody used it
    Z, net, info = train.fit(cfg, X, mask, pos, split, log=lambda *a: None, device="cpu")
    met, err = train.evaluate(Z, pos, split, mask, cfg, "cpu")
    assert Z.shape == (len(pos), 3) and err["e3d"].shape == (1, met["n"])
    assert np.allclose(err["e3d"][0], np.linalg.norm(Z[err["ids"]] - pos[err["ids"]], axis=1))
    assert met["median"] < 25 and len(net.aux) == (2 if pipeline == "feat" else 0) and "active_end" not in info


def test_only_the_train_sources_teach():
    """Other positions for val and test do not change anything."""
    cfg, X, mask, pos, split = small(*PIPES[1], steps=40)
    cfg["method"] = "supervised"
    other = pos.copy()
    other[np.r_[split["val"], split["test"]]] += 1000
    quiet = dict(log=lambda *a: None, device="cpu")
    assert np.array_equal(train.fit(cfg, X, mask, pos, split, **quiet)[0], train.fit(cfg, X, mask, other, split, **quiet)[0])


def test_batches():
    has = np.ones(50, bool)
    has[3] = False
    s = Sources(np.arange(0, 40), has)
    b = s.sample(20)
    assert s.n == 39 and len(set(b.tolist())) == 20 and 3 not in s.sample(1000).tolist() and len(s.sample(1000)) == 39


def test_unknown_method():
    cfg, X, mask, pos, split = small(*PIPES[0], steps=40)
    cfg["method"] = "supervisd"
    with pytest.raises(ValueError):
        train.fit(cfg, X, mask, pos, split, log=lambda *a: None, device="cpu")


def test_trial_and_crossval(tmp_path):
    tun, data = setup(*PIPES[1])
    tun = merge(tun, {"base": {"method": "supervised"}})
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0))
    study.optimize(lambda t: T.objective(t, tun, data, "rural_lawn", "feat", "gru", tmp_path, "cpu"), n_trials=1)
    out, t = tmp_path / "trial_000", study.trials[0]
    assert t.value == json.loads((out / "metrics.json").read_text())["median"] and list(t.intermediate_values) == [50, 75]
    assert np.load(out / "chart.npz")["Z"].shape[1] == 3 and "out.weight" in torch.load(out / "model.pt")
    cfg = V.run_config(out)
    assert cfg["method"] == "supervised"
    (out / "cv").mkdir()
    for k in range(2):
        V.one_fold(cfg, data, k, out / "cv", 2, "cpu")
    assert np.isfinite(V.collect(out / "cv", 2, cfg)["median"])
