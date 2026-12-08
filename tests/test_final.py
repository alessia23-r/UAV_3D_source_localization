"""Final models: the choice comes from the cross validation and does not change, the trajectories are all there."""
import json

import pytest

from src.charting.common import final as F


def study(root, scene, model, med, cv):
    d = root / f"{scene}_lawn" / model / "trial_003"
    (d / "cv").mkdir(parents=True)
    (d.parent / "study.log").write_text("")
    (d / "metrics.json").write_text(json.dumps(dict(median=med)))
    p, h = model.split("_")
    (d / "config.json").write_text(json.dumps(dict(waypoints="lawn20x20", eval_set="val", pipeline=p, model=dict(head=h), calib={}, train=dict(steps=9))))
    if cv:
        (d / "cv" / "cv.json").write_text(json.dumps(dict(median=cv)))
    return d


def test_choice(tmp_path):
    root, out = tmp_path / "optuna", tmp_path / "final"
    out.mkdir()
    with pytest.raises(SystemExit):
        F.choose("rural", out=out, root=root)
    study(root, "rural", "feat_gru", 1.0, 1.5)                        # best in the tuning, not in the cross validation
    study(root, "rural", "feat_mlp", 1.1, 1.2)
    d = study(root, "rural", "csi_gru", 2.0, None)
    with pytest.raises(SystemExit):                                   # a cross validation is missing
        F.choose("rural", out=out, root=root)
    (d / "cv" / "cv.json").write_text(json.dumps(dict(median=2.1)))
    c = F.choose("rural", out=out, root=root)
    assert c["model"] == "feat_mlp" and c["waypoints"] == "lawn20x20"
    (out / "rural.json").write_text(json.dumps(c))
    (d / "cv" / "cv.json").write_text(json.dumps(dict(median=0.1)))   # later results do not change it
    assert F.choose("rural", out=out, root=root)["model"] == "feat_mlp"
    with pytest.raises(SystemExit):
        F.choose("rural", "csi_gru", out=out, root=root)


@pytest.mark.parametrize("scene,main,n", [("plain", "lawn20x20", 6), ("rural", "lawn20x20", 7), ("urbandlr", "lawn20x20", 9), ("urbandlr", "lawn40x40", 10)])
def test_trajectories(scene, main, n):
    pytest.importorskip("shapely")
    t = F.trajectories(scene, main)
    assert len(t) == len(set(t)) == n and t[0] == (f"{scene}_lawn", main)


def test_config(tmp_path):
    d = study(tmp_path, "rural", "feat_gru", 1.0, 1.5)
    (d / "calibration.json").write_text(json.dumps(dict(net=dict(width=512))))
    c = F.final_config(d, "rural_circle", "all")
    assert (c["scenario"], c["waypoints"], c["eval_set"], c["train"]["steps"]) == ("rural_circle", "all", "test", 9)
    assert c["calib"]["net"]["width"] == 512
    t = F.final_config(d, "rural_circle", "all", test=True)
    assert t["eval_set"] == "val" and t["train"]["steps"] == 100
