"""Study on the complexity: only the widths change, and the size of the network follows them."""
import json

import numpy as np
import pytest

from src.charting.common import scaling as S
from src.charting.common import tuning as T
from src.charting.common.complexity import network_cost, profile
from tests.test_train_smoke import PIPES
from tests.test_trial import setup

TUN = T.load()


@pytest.mark.parametrize("pipeline,D", [("csi", 2 * 16 * 124), ("feat", 2240)])
@pytest.mark.parametrize("head", list(TUN["heads"]))
def test_scaled(pipeline, D, head):
    for p in T.sobol(T.space(TUN, head), 4):
        cfg = T.config(TUN, "rural_lawn", pipeline, head, p)
        cost = []
        for f in (0.25, 0.5, 1, 2):
            c = S.scaled(cfg, f)
            assert {k: v for k, v in c.items() if k != "model"} == {k: v for k, v in cfg.items() if k != "model"}
            a, b = c["model"]["dims"], cfg["model"]["dims"]
            assert a["nf"] == b["nf"] * f and a["ro"] == b["ro"] * f and a[S.WIDTH[head]] == b[S.WIDTH[head]] * f
            assert all(a[k] == b[k] for k in b if k not in ("nf", "ro", S.WIDTH[head]))
            cost.append(network_cost(c, D, 6, 3.0))
        for k in ("params", "flops_max", "flops_mean"):
            assert np.all(np.diff([x[k] for x in cost]) > 0), k
        assert cost[2] == network_cost(cfg, D, 6, 3.0)


def test_one_size(tmp_path):
    tun, data = setup(*PIPES[0])
    p = T.sobol(T.space(tun, "gru"), 1)[0]
    cfg = S.scaled(T.config(tun, "rural_lawn", "csi", "gru", p), 0.25)
    m = S.one_size(cfg, data, tmp_path / "size_0.25", "cpu")
    z = json.loads((tmp_path / "size_0.25" / "metrics.json").read_text())
    assert z["median"] == m["median"] and z["params"] > 0 and (tmp_path / "size_0.25" / "errors.npz").exists()
    assert not (tmp_path / "size_0.25" / "resume.pt").exists()                 # the save goes away at the end


@pytest.mark.parametrize("pipeline,D", PIPES)
def test_profile(tmp_path, pipeline, D):
    tun, data = setup(pipeline, D)
    p = T.sobol(T.space(tun, "gru"), 1)[0]
    s = profile(T.config(tun, "rural_lawn", pipeline, "gru", p), data, tmp_path / "profile", "cpu")
    assert json.loads((tmp_path / "profile" / "summary.json").read_text())["train"]["step_ms"] == s["train"]["step_ms"]
    for k in ("train", "infer"):
        parts = s[k]["parts_ms"]
        assert s[k]["step_ms"] > 0 and "head" in "".join(parts) and (tmp_path / "profile" / f"{k}.txt").exists()
        assert all(v > 0 for v in parts.values()) and sum(parts.values()) < s[k]["step_ms"]      # forward only, inside the step
        assert not s[k]["gpu_busy"] <= 1 or s[k]["gpu_busy_ms"] <= s[k]["step_ms"]            # NaN on the CPU
    assert len(list((tmp_path / "profile" / "tb").glob("*.pt.trace.json"))) == 2


def test_one_size_stop_and_go_on(tmp_path, monkeypatch):
    """A network of the size study (and of final.py, which uses one_size) goes on from its save after a stop."""
    tun, data = setup(*PIPES[0])
    p = T.sobol(T.space(tun, "gru"), 1)[0]
    cfg = S.scaled(T.config(tun, "rural_lawn", "csi", "gru", p), 0.25)
    m0 = S.one_size(cfg, data, tmp_path / "a", "cpu")
    real = S.train.Resume
    monkeypatch.setattr(S.train, "Resume", type("Stopped", (real,), {"__init__": lambda self, path, every: real.__init__(self, path, every, stop_at=17)}))
    with pytest.raises(real.Stop):
        S.one_size(cfg, data, tmp_path / "b", "cpu")
    assert (tmp_path / "b" / "resume.pt").exists()
    monkeypatch.setattr(S.train, "Resume", real)
    m1 = S.one_size(cfg, data, tmp_path / "b", "cpu")
    assert "resumed at step 17" in (tmp_path / "b" / "log.txt").read_text() and not (tmp_path / "b" / "resume.pt").exists()
    assert m0["median"] == m1["median"]


def test_gpu_busy_is_a_union():
    """Overlapping kernels and work after the last step count once, inside the window of the recorded steps."""
    from types import SimpleNamespace as N
    from torch.autograd import DeviceType
    from src.charting.common.complexity import _summary
    ev = lambda name, dev, a, b: N(name=name, device_type=dev, time_range=N(start=a, end=b))   # noqa: E731
    cpu, gpu = DeviceType.CPU, DeviceType.CUDA
    prof = N(events=lambda: [ev("ProfilerStep#4", cpu, 0, 1000), ev("ProfilerStep#5", cpu, 1000, 2000),
                             ev("ProfilerStep#4", gpu, 0, 2000), ev("part:rows", gpu, 0, 2000),
                             ev("k1", gpu, 100, 600), ev("k2", gpu, 400, 900), ev("copy", gpu, 1500, 2600)])
    s = _summary(prof, 2, {})
    assert s["step_ms"] == 1.0 and s["gpu_busy_ms"] == (800 + 500) / 1000 / 2 and s["gpu_busy"] == 1300 / 2000


def test_size_one_and_calibration_cost(tmp_path):
    """Size 1 is the run itself placed with the chosen calibration network (same numbers as the run with its own network),
    and the costs are given for the large network, the calibration network and the two together."""
    tun, data = setup(*PIPES[0])
    p = T.sobol(T.space(tun, "gru"), 1)[0]
    cfg = T.config(tun, "rural_lawn", "csi", "gru", p)
    run = tmp_path / "trial_000"
    m0 = S.one_size(cfg, data, run, "cpu")
    same = S.size_one(run, data, tmp_path / "same", "cpu")             # no calibration.json: the network of the run
    assert same["median"] == m0["median"] and same["params"] == m0["params"]
    (run / "calibration.json").write_text(json.dumps({"net": {"width": 16, "lr": 1e-3, "wd": 1e-4, "iters": 100}}))
    m = S.size_one(run, data, run / "size_1", "cpu")
    d = cfg["model"]["odim"]
    assert m["calib_width"] == 16 and m["params_calib"] == d * 16 + 16 + 3 * 16 + 3 and m["flops_calib"] == 2 * (d * 16 + 3 * 16)
    assert m["params_total"] == m["params"] + m["params_calib"] and m["flops_max_total"] == m["flops_max"] + m["flops_calib"]
    assert m["params"] == m0["params"] and m["flops_max"] == m0["flops_max"] and m["median"] != m0["median"]
    assert json.loads((run / "size_1" / "config.json").read_text())["calib"]["net"]["width"] == 16
    z = np.load(run / "size_1" / "errors.npz")
    assert z["e3d"].shape[1] == len(z["ids"]) and "keep" in z.files
    assert json.loads((run / "size_1" / "metrics.json").read_text())["median"] == m["median"]
