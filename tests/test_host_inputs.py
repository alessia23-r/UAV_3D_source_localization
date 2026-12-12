"""Inputs left on the host (train.HostInputs): every batch holds exactly the numbers of the whole matrix on the device
(train.to_device), so a training gives the same network and the same chart."""
import numpy as np
import pytest
import torch

from src.charting.common import train as T
from test_train_smoke import small


def matrix(seed=0, S=60, W=7, D=5):
    g = np.random.default_rng(seed)
    X = (g.standard_normal((S, W, D)) * 3 + 1).astype(np.float32)
    mask = g.random((S, 5)) > 0.3
    keep = np.array([6, 0, 3, 2, 5])
    scale = g.random(S).astype(np.float32) + 0.5
    mu, sd = T.standardise(X, mask, np.arange(40), keep, seed=0, scale=scale)
    return X, mask, keep, scale, mu, sd


def test_same_batches():
    X, mask, keep, scale, mu, sd = matrix()
    for sc in (scale, None):
        G = T.to_device(X, mask, mu, sd, "cpu", keep, chunk=16, scale=sc)
        H = T.HostInputs(X, mask, mu, sd, "cpu", keep, scale=sc)
        assert len(H) == len(G) and G.dtype == H[[0]].dtype == torch.float16
        for idx in (torch.tensor([5, 3, 59, 3, 0, 5]), np.arange(60), slice(10, 33), slice(50, 80)):
            assert torch.equal(G[idx], H[idx])


def test_memory_mapped(tmp_path):
    X, mask, keep, scale, mu, sd = matrix(1)
    np.save(tmp_path / "x.npy", X)
    Xm = np.load(tmp_path / "x.npy", mmap_mode="r")
    G = T.to_device(X, mask, mu, sd, "cpu", keep, scale=scale)
    H = T.HostInputs(Xm, mask, mu, sd, "cpu", keep, scale=scale)
    idx = torch.from_numpy(np.random.default_rng(2).integers(60, size=200))
    assert torch.equal(G[idx], H[idx]) and torch.equal(G[0:60], H[0:60])


def test_choice(monkeypatch):
    X, mask, keep, scale, mu, sd = matrix()
    monkeypatch.setenv("CHART_INPUTS", "host")
    assert isinstance(T.inputs(X, mask, mu, sd, "cpu", keep, log=lambda *a: None), T.HostInputs)
    monkeypatch.setenv("CHART_INPUTS", "gpu")
    assert torch.is_tensor(T.inputs(X, mask, mu, sd, "cpu", keep, log=lambda *a: None))
    monkeypatch.delenv("CHART_INPUTS")
    assert torch.is_tensor(T.inputs(X, mask, mu, sd, "cpu", keep, log=lambda *a: None))     # no GPU: on the device


@pytest.mark.parametrize("pipeline,D", [("feat", 256 + 16 * 8), ("csi", 2 * 16 * 8)])
def test_same_training(monkeypatch, pipeline, D):
    """The same training with the matrix on the device and left on the host: identical weights and chart."""
    out = {}
    for where in ("gpu", "host"):
        monkeypatch.setenv("CHART_INPUTS", where)
        cfg, X, mask, pos, split = small(pipeline, D, steps=40)
        Z, net, _ = T.fit(cfg, X, mask, pos, split, log=lambda *a: None, device="cpu")
        out[where] = Z, {k: v.clone() for k, v in net.state_dict().items()}
    assert np.array_equal(out["gpu"][0], out["host"][0])
    assert all(torch.equal(out["gpu"][1][k], out["host"][1][k]) for k in out["gpu"][1])
