"""Search space of the tuning: the proposals are inside it and every one gives a network that works."""
import optuna
import pytest
import torch

from src.charting.common import tuning as T
from src.charting.common.train import default_config, pipeline_modules

TUN = T.load()
HEADS = list(TUN["heads"])


def inside(p, sp):
    for k, v in sp.items():
        lo, hi = (None, None) if isinstance(v, list) else next(iter(v.values()))
        assert p[k] in v if isinstance(v, list) else lo <= p[k] <= hi, (k, p[k])


@pytest.mark.parametrize("head", HEADS)
def test_size_of_the_space(head):
    assert len(T.space(TUN, head)) == (13 if head == "tf" else 12)


@pytest.mark.parametrize("head", HEADS)
def test_sobol_points(head):
    sp = T.space(TUN, head)
    pts = T.sobol(sp, TUN["sobol"])
    assert len(pts) == TUN["sobol"] and pts == T.sobol(sp, TUN["sobol"])
    for p in pts:
        inside(p, sp)
    for k, v in sp.items():                                           # 10 points meet every value of the lists
        if isinstance(v, list):
            assert {p[k] for p in pts} == set(v), k


@pytest.mark.parametrize("head", HEADS)
def test_optuna_takes_the_sobol_points(head):
    """Enqueued points come back unchanged, then Optuna proposes its own."""
    optuna.logging.set_verbosity(optuna.logging.ERROR)
    sp = T.space(TUN, head)
    pts = T.sobol(sp, 4)
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0))
    for p in pts:
        study.enqueue_trial(p)
    got = []
    study.optimize(lambda t: got.append(T.suggest(t, sp)) or 0.0, n_trials=6)
    assert got[:4] == pts
    for p in got:
        inside(p, sp)


@pytest.mark.parametrize("pipeline,D", [("csi", 2 * 16 * 124), ("feat", 2240)])
@pytest.mark.parametrize("head", HEADS)
def test_config_and_network(pipeline, D, head):
    base = default_config(pipeline)
    for p in T.sobol(T.space(TUN, head), 3):
        cfg = T.config(TUN, "rural_lawn", pipeline, head, p)
        m, t = cfg["model"], cfg["train"]
        assert (m["row"], m["head"], cfg["waypoints"], cfg["eval_set"]) == ("array", head, "lawn20x20", "val")
        assert t["lr"] == p["train.lr"] and t["steps"] == p["train.steps"] and m["dims"]["nf"] == p["model.dims.nf"]
        assert cfg["loss"] == base["loss"] and cfg["triplets"] == base["triplets"]
        net = pipeline_modules(pipeline)[1].Net(D, 5, m["row"], m["head"], m["size"], m["odim"], dims=m["dims"])
        assert net(torch.randn(2, 5, D), torch.ones(2, 5))[0].shape == (2, 32)
