"""One trial of the tuning on a small synthetic scenario, and the count of the operations."""
import json

import numpy as np
import optuna
import pytest
import torch
from torch.utils.flop_counter import FlopCounterMode

from src.charting.common import tuning as T
from src.charting.common.complexity import flops, macs
from src.charting.common.train import pipeline_modules
from src.metrics.metrics import STATS
from tests.test_train_smoke import PIPES, small

optuna.logging.set_verbosity(optuna.logging.ERROR)


def setup(pipeline, D):
    tun = T.load()
    tun["space"] = dict(tun["space"], **{"train.steps": [40], "train.batch": [16], "model.dims.nf": [16]})
    _, X, mask, pos, split = small(pipeline, D)
    mask[0] = False                                                   # a source that nobody hears
    data = dict(X=X, mask=mask, pos=pos, split=split, keep=np.arange(X.shape[1]), cols=np.arange(X.shape[1]), scale=None,
                W_all=X.shape[1])
    tun["base"]["calib"] = {"frac": 0.2, "net": {"width": 64, "iters": 300}}
    return tun, data


@pytest.mark.parametrize("pipeline,D", PIPES)
@pytest.mark.parametrize("head", ["mlp", "gru", "lstm", "tf"])
def test_trial(tmp_path, pipeline, D, head):
    tun, data = setup(pipeline, D)
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0))
    study.optimize(lambda t: T.objective(t, tun, data, "rural_lawn", pipeline, head, tmp_path, "cpu"), n_trials=1)
    t, out = study.trials[0], tmp_path / "trial_000"
    met = json.loads((out / "metrics.json").read_text())
    assert t.value == met["median"] and list(t.intermediate_values) == [50, 75]
    for k in (*STATS, "tw", "ct", "ks", "params", "flops_max", "flops_mean", "step_ms", "infer_ms"):
        assert np.isfinite(met[k]) and t.user_attrs[k] == met[k], k
    assert 0 < met["flops_mean"] < met["flops_max"]
    net = pipeline_modules(pipeline)[1].Net(D, data["mask"].shape[1], "array", head, "M", 32,
                                            dims=json.loads((out / "config.json").read_text())["model"]["dims"])
    net.load_state_dict(torch.load(out / "model.pt"))
    assert np.load(out / "chart.npz")["Z"].shape == (len(data["pos"]), 32) and (out / "errors.npz").exists()


def test_pruned_trial(tmp_path):
    """Stopped at the first check: no results, but the size of the network is known."""
    tun, data = setup(*PIPES[0])
    study = optuna.create_study(pruner=optuna.pruners.ThresholdPruner(upper=0.0))
    study.optimize(lambda t: T.objective(t, tun, data, "rural_lawn", "csi", "mlp", tmp_path, "cpu"), n_trials=1)
    t = study.trials[0]
    assert t.state == optuna.trial.TrialState.PRUNED and list(t.intermediate_values) == [50]
    assert t.user_attrs["params"] > 0 and not (tmp_path / "trial_000" / "model.pt").exists()


@pytest.mark.parametrize("pipeline,D", [("csi", 2 * 16 * 124), ("feat", 2240)])
def test_flops_against_torch(pipeline, D):
    """The same count as the tool of PyTorch on the mlp head (it does not know GRU and LSTM)."""
    net = pipeline_modules(pipeline)[1].Net(D, 12, "array", "mlp", "M", 32).eval()
    mk = torch.zeros(1, 12)
    mk[:, :5] = 1
    with FlopCounterMode(display=False) as c, torch.no_grad():
        net(torch.zeros(1, 12, D), mk)
    assert flops(net, D, 12, 5) == c.get_total_flops()
    f = [flops(net, D, 12, u) for u in (1, 2, 12)]
    assert f[2] - f[0] == 11 * (f[1] - f[0])                          # linear in the usable waypoints


def test_macs_of_the_recurrent_layers():
    """By hand: 10 steps, input 5, memory 7, 2 directions, 2 layers (the second one reads 14 numbers)."""
    x = torch.zeros(1, 10, 5)
    for cls, gates in ((torch.nn.GRU, 3), (torch.nn.LSTM, 4)):
        m = cls(5, 7, 2, batch_first=True, bidirectional=True)
        assert macs(m, x, None) == 10 * 2 * gates * 7 * ((5 + 7) + (14 + 7))
