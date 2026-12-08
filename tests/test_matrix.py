"""Input matrix with a part of the waypoints: the same numbers from the file with all of them and from the small one."""
import numpy as np
import pytest

from src.charting.common import data as D
from src.charting.common.train import pipeline_modules, standardise, to_device
from src.receiver.receiver import LAGS

KEEP = np.array([5, 2, 3])                                            # not in the order of the file


def record(S=12, W=7):
    g = np.random.default_rng(0)
    mask = g.random((S, W)) > 0.3
    mask[0] = False                                                   # never heard
    mask[1] = False
    mask[1, 0] = True                                                 # heard only at a waypoint that is not kept
    h = (g.standard_normal((S * W, 16, LAGS.size)) + 1j * g.standard_normal((S * W, 16, LAGS.size))).astype(np.complex64)
    h *= g.uniform(0.1, 3, (S * W, 1, 1)).astype(np.float32)
    return dict(S=S, W=W, mask=mask, row=np.arange(S * W).reshape(S, W), lhat=np.full((S, W), LAGS[4]), file=dict(h_hat=h))


def seen_by_the_network(rec, pipeline, cfg):
    X, cols, scale = pipeline_modules(pipeline)[0].build(rec, "x", cfg, keep=KEEP, name="part")
    mask = rec["mask"][:, KEEP]
    mu, sd = standardise(X, mask, np.arange(2, 12), cols, scale=scale)
    raw = np.asarray(X)[:, cols] * (1 if scale is None else scale[:, None, None])
    return raw, to_device(X, mask, mu, sd, "cpu", cols, scale=scale).numpy()


@pytest.mark.parametrize("pipeline", ["csi", "feat"])
def test_part_of_the_waypoints(tmp_path, monkeypatch, pipeline):
    monkeypatch.setattr(D, "CACHE", tmp_path)
    rec, cfg = record(), dict(whiten="none") if pipeline == "csi" else {}
    inp = pipeline_modules(pipeline)[0]
    a, ga = seen_by_the_network(rec, pipeline, cfg)
    files = list(tmp_path.iterdir())
    assert len(files) == 1 and files[0].stem.endswith("_part") and np.load(files[0]).shape == (12, 3, inp.D)
    X, cols, scale = inp.build(rec, "x", cfg)                         # now the file with every waypoint
    assert X.shape == (12, 7, inp.D) and np.array_equal(cols, np.arange(7)) and scale is None
    b, gb = seen_by_the_network(rec, pipeline, cfg)
    assert len(list(tmp_path.iterdir())) == 2
    np.testing.assert_allclose(a, b, rtol=1e-4, atol=1e-6)
    np.testing.assert_allclose(ga, gb, atol=5e-3)                     # float16 on the GPU
    if pipeline == "csi":                                             # norm 1 over the kept waypoints
        e = (a.astype(float) ** 2).sum((1, 2))
        on = rec["mask"][:, KEEP].any(1)
        assert np.allclose(e[on], 1, atol=1e-4) and not a[~on].any()


def test_old_layout(tmp_path, monkeypatch):
    """A file made with another number of waypoints is not used by mistake."""
    monkeypatch.setattr(D, "CACHE", tmp_path)
    inp = pipeline_modules("feat")[0]
    inp.build(record(W=7), "x", {})
    with pytest.raises(ValueError):
        inp.build(record(W=6), "x", {})
