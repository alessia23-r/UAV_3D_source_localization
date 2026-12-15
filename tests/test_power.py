"""Sources at different transmit powers (src/charting/common/power.py): input files of another power, inputs mixed
source by source, and the whole study on a small synthetic scenario."""
import json

import numpy as np
import pandas as pd

from src.charting.common import data as D
from src.charting.common import power as PW
from src.charting.common.train import pipeline_modules
from test_matrix import record
from test_train_smoke import small


def test_file_of_another_power(tmp_path, monkeypatch):
    monkeypatch.setattr(D, "CACHE", tmp_path)
    inp = pipeline_modules("feat")[0]
    inp.build(record(), "x", {})
    inp.build(dict(record(), p_tx=10.0), "x", {})
    inp.build(dict(record(), p_tx=20.0), "x", {})                      # the default power: the same file as without p_tx
    assert sorted(f.name for f in tmp_path.iterdir()) == ["x_P10_feat.npy", "x_feat.npy"]


def test_mix(tmp_path):
    g = np.random.default_rng(1)
    S, W, D_ = 30, 6, 4
    Xs = [g.standard_normal((S, W, D_)).astype(np.float32) for _ in range(3)]
    colss = [np.array([4, 1, 2])] * 3
    masks = [g.random((S, 3)) > 0.3 for _ in range(3)]
    scales = [g.random(S) for _ in range(3)]
    choice = g.integers(3, size=S)
    X, mask, scale = D.mix(Xs, colss, masks, scales, choice, tmp_path / "m.npy", chunk=7)
    for s in range(S):
        c = choice[s]
        assert np.array_equal(X[s], Xs[c][s][[4, 1, 2]]) and np.array_equal(mask[s], masks[c][s]) and scale[s] == scales[c][s]
    X2, *_ = D.mix(Xs, colss, masks, scales, choice, tmp_path / "m.npy")        # read back from the file
    assert np.array_equal(X, X2)
    assert D.mix(Xs, colss, masks, [None] * 3, choice, tmp_path / "n.npy")[2] is None


def test_study(tmp_path, monkeypatch):
    """Every network on every condition; ens_true is the network of the true power, source by source; a second run
    only reads what is saved."""
    cfg, X, mask, pos, split = small("feat", 256 + 16 * 8, steps=30)
    cfg = dict(cfg, waypoints="all", eval_set="val")
    S, W = X.shape[:2]
    g = np.random.default_rng(2)
    base = g.standard_normal(X.shape).astype(np.float32)
    noisy = {p: X + 0.3 * 10 ** (-p / 20) * base for p in PW.SWEEP}           # less noise at a higher power
    snr = {p: g.normal(p, 2, (S, W)) for p in PW.POWERS}

    def fake_data(scenario, cfg_, name, seed):
        if name == "mix":
            idx = np.random.default_rng(seed).integers(len(PW.POWERS), size=S)
            Xn = np.stack([noisy[q] for q in PW.POWERS])[idx, np.arange(S)]
        else:
            Xn = noisy[PW.p_of(name)]
        return dict(X=Xn, mask=mask, pos=pos, split=split, cols=np.arange(W), scale=None)

    def fake_rec(scenario, p_tx_dbm=20.0):
        return dict(S=S, W=W, q=np.c_[np.arange(W), np.zeros(W), np.full(W, 20.0)], mask=mask, snr=snr[p_tx_dbm],
                    split=split)

    monkeypatch.setattr(PW, "data", fake_data)
    monkeypatch.setattr(PW, "load_received", fake_rec)
    monkeypatch.setattr(PW, "config", lambda *a: json.loads(json.dumps(cfg)))
    monkeypatch.setattr(PW, "ROOT", tmp_path)
    monkeypatch.setattr(PW, "select", lambda q, wp, sc: np.arange(len(q)))
    PW.main("x", "feat", "gru", device="cpu", separate=False)
    out = tmp_path / "results" / "power" / "x" / "feat_gru"
    t = pd.read_csv(out / "summary.csv")
    n = len(PW.CONDS) * (len(PW.NETS) + 2) + len(PW.EXTRA) * len(PW.RANGE_NETS)   # the sweep: P10 and P20
    assert len(t) == n and set(t["way"]) == set(PW.NETS) | {"ens_true", "ens_est"}
    for n in PW.RANGE_NETS:
        assert set(t[t.way == n]["condition"]) == set(PW.CONDS) | set(PW.EXTRA)
    assert set(PW.EXTRA) & set(t[t.way == "P30"]["condition"]) == set()
    for c in PW.CONDS:
        z = np.load(out / f"power_{c}.npz")
        ens = np.load(out / f"eval_ens_true_on_{c}.npz")
        for i in range(len(z["ids"])):
            one = np.load(out / f"eval_P{PW.POWERS[z['true'][i]]:g}_ens_on_{c}.npz")
            assert np.array_equal(ens["e3d"][:, i], one["e3d"][:, i])
    for x in PW.EXPERTS:                                               # at its own power the expert is calibrated as alone
        a, b = np.load(out / f"eval_{x}_ens_on_{x}.npz"), np.load(out / f"eval_{x}_on_{x}.npz")
        assert np.array_equal(a["ids"], b["ids"]) and a["e3d"].shape == b["e3d"].shape
    acc = t[t.way == "ens_est"].set_index("condition")["class_accuracy"]
    assert (acc > 0.9).all()                                           # the SNR classes are far apart here
    before = {f.name: f.stat().st_mtime for f in out.glob("eval_P*")}
    PW.main("x", "feat", "gru", device="cpu", separate=False)
    assert before == {f.name: f.stat().st_mtime for f in out.glob("eval_P*")}


def test_one_process_per_network(tmp_path, monkeypatch):
    """main starts a process for every network that is not done (--net), and only for those."""
    test_study(tmp_path, monkeypatch)                                   # everything done once, in this process
    out = tmp_path / "results" / "power" / "x" / "feat_gru"
    for f in out.glob("eval_mix_on_*.npz"):
        f.unlink()
    calls = []

    def fake_run(cmd, check):
        calls.append(cmd)
        net = cmd[cmd.index("--net") + 1]
        cfg, o = PW.setup("x", "feat", "gru", None)
        PW.run_net(o, "x", cfg, net, "cpu")

    monkeypatch.setattr(PW.subprocess, "run", fake_run)
    PW.main("x", "feat", "gru", device="cpu")
    assert len(calls) == 1 and calls[0][-2:] == ["--net", "mix"] and calls[0][1:3] == ["-m", "src.charting.common.power"]
    assert all((out / f"eval_mix_on_{c}.npz").exists() for c in PW.CONDS)
