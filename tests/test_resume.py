"""A training stopped (time limit of a job) and started again from its saved state gives the same network and the same
chart as a training never stopped; the tuning finds the file of its trial by the parameters and removes it at the end."""
import numpy as np
import pytest
import torch

from src.charting.common import train as T
from src.charting.common import tuning as TU
from test_train_smoke import small


CASES = [("csi", 2 * 16 * 8, "tf", "cpu"), ("feat", 256 + 16 * 8, "gru", "cpu"),
         pytest.param("feat", 256 + 16 * 8, "gru", "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(),
                                                                                    reason="needs a GPU"))]


@pytest.mark.parametrize("pipeline,D,head,device", CASES)
def test_stop_and_go_on(tmp_path, pipeline, D, head, device):
    cfg, X, mask, pos, split = small(pipeline, D, steps=40)
    cfg["model"]["head"] = head
    cfg["model"]["dims"] = {"drop": 0.2}                              # dropout: the random generators must go on too
    seen = []
    Z0, net0, _ = T.fit(cfg, X, mask, pos, split, log=lambda *a: None, device=device, checks=(0.25, 0.75),
                        on_check=lambda s, Z: seen.append(s))
    loaded = []
    res = T.Resume(tmp_path / "r.pt", every=1e9, state={"reports": []}, on_load=loaded.append, stop_at=17)
    with pytest.raises(T.Resume.Stop):
        T.fit(cfg, X, mask, pos, split, log=lambda *a: None, device=device, checks=(0.25, 0.75),
              on_check=lambda s, Z: res.state["reports"].append(s), resume=res)
    assert res.path.exists() and res.state["reports"] == [0.25]
    res2 = T.Resume(tmp_path / "r.pt", every=1e9, state={"reports": []}, on_load=loaded.append)
    late = []
    Z1, net1, info = T.fit(cfg, X, mask, pos, split, log=lambda *a: None, device=device, checks=(0.25, 0.75),
                           on_check=lambda s, Z: late.append(s), resume=res2)
    assert loaded == [{"reports": [0.25]}] and late == [0.75]          # the check before the stop is not done again
    if device == "cpu":
        assert np.array_equal(Z0, Z1)
        assert all(torch.equal(a, b) for a, b in zip(net0.state_dict().values(), net1.state_dict().values()))
    else:          # on the GPU two runs differ in the last digits anyway (atomic sums): here it must run and stay close
        assert np.allclose(Z0, Z1, rtol=1e-2, atol=1e-2)


def test_file_of_a_trial(tmp_path):
    a = TU.resume_point(tmp_path, {"train.lr": 1e-3, "model.dims.nf": 32}, print, print)
    b = TU.resume_point(tmp_path, {"model.dims.nf": 32, "train.lr": 1e-3}, print, print)
    c = TU.resume_point(tmp_path, {"model.dims.nf": 64, "train.lr": 1e-3}, print, print)
    assert a.path == b.path != c.path and a.path.parent == tmp_path / "resume"


def test_unreadable_state_starts_again(tmp_path):
    """A broken file of the saved state (22 December 2026: "failed finding central directory") does not stop the
    training: it is moved aside and the training starts from step 0, with the same result as a new one."""
    cfg, X, mask, pos, split = small("feat", 256 + 16 * 8, steps=40)
    Z0, _, _ = T.fit(cfg, X, mask, pos, split, log=lambda *a: None, device="cpu")
    (tmp_path / "r.pt").write_bytes(b"PK\x03\x04 not a whole file")
    lines = []
    Z1, _, _ = T.fit(cfg, X, mask, pos, split, log=lines.append, device="cpu", resume=T.Resume(tmp_path / "r.pt", every=1e9))
    assert np.array_equal(Z0, Z1) and (tmp_path / "r.bad").exists() and not (tmp_path / "r.pt").exists()
    assert any("unreadable" in l for l in lines)
