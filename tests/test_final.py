"""Final models: one architecture for all the scenes from the cross validation, the trajectories are all there."""
import json

import pytest

from src.charting.common import choice as C
from src.charting.common import final as F
from src.metrics.metrics import STATS


def study(root, scene, model, med, cv, **tail):
    d = root / f"{scene}_lawn" / model / "trial_003"
    (d / "cv").mkdir(parents=True)
    (d.parent / "study.log").write_text("")
    (d / "metrics.json").write_text(json.dumps(dict(median=med)))
    p, h = model.split("_")
    (d / "config.json").write_text(json.dumps(dict(waypoints="lawn20x20", eval_set="val", pipeline=p, model=dict(head=h), calib={}, train=dict(steps=9))))
    if cv:
        (d / "cv" / "cv.json").write_text(json.dumps(dict(dict.fromkeys(STATS, cv), **tail)))
    return d


def everything(root):
    for scene, cv in dict(plain=dict(feat_gru=1.0, feat_lstm=1.2, csi_gru=2.0), rural=dict(feat_gru=2.1, feat_lstm=2.0, csi_gru=3.0),
                          urbandlr=dict(feat_gru=10.0, feat_lstm=9.9)).items():
        for m, v in cv.items():
            study(root, scene, m, v - 0.3, v)


def test_one_choice_for_all_the_scenes(tmp_path):
    with pytest.raises(SystemExit):                                   # no study
        C.choose(root=tmp_path)
    everything(tmp_path)
    c = C.choose(root=tmp_path)                                       # lstm is the best in two scenes, but by very little
    assert c["model"] == "feat_gru" and list(c["scores"]) == ["feat_gru", "feat_lstm"]
    assert c["scores"]["feat_gru"]["score"] == pytest.approx((1 + 2.1 / 2.0 + 10 / 9.9) / 3)
    assert set(c["scenes"]) == set(C.SCENES) and c["scenes"]["rural"]["waypoints"] == "lawn20x20"
    assert C.choose(root=tmp_path, model="feat_lstm")["model"] == "feat_lstm"
    with pytest.raises(SystemExit):                                   # no study of it in urbandlr
        C.choose(root=tmp_path, model="csi_gru")
    study(tmp_path, "urbandlr", "csi_gru", 8.0, None)                 # its cross validation is not complete
    with pytest.raises(SystemExit):
        C.choose(root=tmp_path)
    assert C.choose(("plain", "rural"), root=tmp_path)["model"] == "feat_gru"


def test_the_tails_count(tmp_path):
    """The best median does not win when its tails are much worse; nothing is written without an approval."""
    for s in C.SCENES:
        study(tmp_path, s, "feat_gru", 1.0, 1.0, p90=4.0, p95=6.0, rmse=3.0)
        study(tmp_path, s, "feat_mlp", 1.1, 1.1, p90=2.0, p95=3.0, rmse=1.5)
    c = C.choose(root=tmp_path)
    x = c["scores"]["feat_mlp"]
    assert c["model"] == c["proposed"] == "feat_mlp" and x["first"] == 9 and x["median"] == pytest.approx(1.1) and x["p95"] == 1
    assert x["score"] == pytest.approx((1.1 + 1 + 1 + 1 + 1.1) / 5)
    other = C.choose(root=tmp_path, model="feat_gru")
    assert other["model"] == "feat_gru" and other["proposed"] == "feat_mlp"


def test_approval(tmp_path, monkeypatch, capsys):
    f = tmp_path / "final" / "choice.json"
    everything(tmp_path)
    real = C.found
    monkeypatch.setattr(C, "FILE", f)
    monkeypatch.setattr(C, "load", lambda: json.loads(f.read_text()))
    monkeypatch.setattr(C, "found", lambda scenes, root=None: real(scenes, tmp_path))
    run = lambda *a: (monkeypatch.setattr("sys.argv", ["choice", *a]), C.main())              # noqa: E731
    run()
    assert not f.exists() and "--approve feat_gru" in capsys.readouterr().out
    run("--approve", "feat_lstm")
    assert json.loads(f.read_text())["model"] == "feat_lstm"
    run()
    with pytest.raises(SystemExit):                                   # already chosen
        run("--approve", "feat_gru")
    assert json.loads(f.read_text())["model"] == "feat_lstm"


def test_plan(tmp_path):
    pytest.importorskip("shapely")
    root, sup, f = tmp_path / "optuna", tmp_path / "supervised", tmp_path / "choice.json"
    with pytest.raises(SystemExit):
        F.plan("rural", file=f, root=root, sup_root=sup)
    everything(root)
    f.write_text(json.dumps(C.choose(root=root)))
    n = len(F.trajectories("rural", "lawn20x20"))
    _, jobs = F.plan("rural", True, file=f, root=root, sup_root=sup)
    assert len(jobs) == len(set(jobs)) == 3 * n                       # every model on every flight, the choice not needed
    with pytest.raises(SystemExit):                                   # the supervised study is not there
        F.plan("rural", False, True, file=f, root=root, sup_root=sup)
    d = study(sup, "rural", "feat_gru", 0.5, 0.6)
    cfg = json.loads((d / "config.json").read_text())
    (d / "config.json").write_text(json.dumps(dict(cfg, method="supervised")))
    _, jobs = F.plan("rural", False, True, file=f, root=root, sup_root=sup)
    assert len(jobs) == 2 * n and jobs[n] == (d, "rural_lawn", "lawn20x20") and [j[1:] for j in jobs[:n]] == [j[1:] for j in jobs[n:]]
    names = [F.folder(*j).name for j in jobs]
    assert names == ["feat_gru"] * n + ["supervised_feat_gru"] * n and len({F.folder(*j) for j in jobs}) == 2 * n


def test_every_model_without_the_choice(tmp_path):
    """--all-models alone needs no choice: the best trial of every study of the scene on every flight."""
    pytest.importorskip("shapely")
    root = tmp_path / "optuna"
    everything(root)
    c, jobs = F.plan("rural", True, file=tmp_path / "none.json", root=root)
    t = F.trajectories("rural", "lawn20x20")
    assert c is None and len(jobs) == 3 * len(t) and {r.parent.name for r, _, _ in jobs} == {"feat_gru", "feat_lstm", "csi_gru"}
    assert F.folder(*jobs[0], F.VAL).parent.parent.parent == F.VAL


@pytest.mark.parametrize("scene,main,n,thin", [("plain", "lawn20x20", 10, ["thin1", "thin3"]),
                                               ("rural", "lawn20x20", 14, ["thin1", "thin3", "thin4"]),
                                               ("urbandlr", "lawn20x20", 18, ["thin1", "thin2", "thin3", "thin4", "thin5"]),
                                               ("urbandlr", "lawn40x40", 18, ["thin1", "thin2", "thin3", "thin4", "thin5"])])
def test_trajectories(scene, main, n, thin):
    """Every flight at 20 m, then the same flights at 100 m, then the levels of the ablation at 20 m not already there
    (plain and rural: thin2 is lawn40x40)."""
    pytest.importorskip("shapely")
    t = F.trajectories(scene, main)
    assert len(t) == len(set(t)) == n + len(thin) and t[0] == (f"{scene}_lawn", main) and t[n // 2] == (f"{scene}_lawn100", main)
    assert [w for s, w in t[:n // 2]] == [w for s, w in t[n // 2:n]] and (f"{scene}_lawn100", "lawn40x40") in t
    assert t[n:] == [(f"{scene}_lawn", w) for w in thin]


def test_config(tmp_path):
    d = study(tmp_path, "rural", "feat_gru", 1.0, 1.5)
    (d / "calibration.json").write_text(json.dumps(dict(net=dict(width=512))))
    c = F.final_config(d, "rural_circle", "all")
    assert (c["scenario"], c["waypoints"], c["eval_set"], c["train"]["steps"]) == ("rural_circle", "all", "test", 9)
    assert c["calib"]["net"]["width"] == 512
    t = F.final_config(d, "rural_circle", "all", test=True)
    assert t["eval_set"] == "val" and t["train"]["steps"] == 100
    v = F.final_config(d, "rural_circle", "all", val=True)
    assert v["eval_set"] == "val" and v["train"]["steps"] == 9


def test_parts():
    """The parts split the networks with no overlap and no gap, and a network stays in its part whatever is done."""
    jobs = list(range(23))
    parts = [F.part(jobs, k, 4) for k in range(4)]
    assert sorted(sum(parts, [])) == jobs and all(set(a).isdisjoint(b) for i, a in enumerate(parts) for b in parts[i + 1:])
    assert F.part(jobs, 0, 1) == jobs and F.part(jobs, 2, 4) == F.part(jobs, 2, 4)
    for bad in ((4, 4), (-1, 4)):
        try:
            F.part(jobs, *bad)
        except ValueError:
            continue
        raise AssertionError(bad)
