"""
Final models, the only place where the test sources are used. For every scene the model with the lowest median error in the
cross validation (crossval.py) is the chosen one. It is trained again from zero on the train and val sources with the
hyperparameters of the tuning, on the serpentine of the tuning and on every other trajectory of the scene (no new tuning),
and measured on the test sources.

    python -m src.charting.common.final --scene rural --list              what will be trained
    python -m src.charting.common.final --scene rural                     the chosen model on every trajectory
    python -m src.charting.common.final --scene rural --all-models        also the other models, on the serpentine only
    python -m src.charting.common.final --run <folder> --scenario plain_circle --waypoints half_right --test        a short try

The choice is written to results/final/<scene>.json at the first launch and does not change afterwards (--model feat_gru to
choose another one, only before). One network at a time on every visible GPU; the same command again does what is missing.

Output in results/final/<scenario>/<waypoints>/<pipeline>_<head>/: the same files as a trial of the tuning.
--test: 100 steps, train sources only, errors on the val sources, in results/final_test/ (the test sources are not touched).
"""
import argparse
import json
from pathlib import Path

import numpy as np

from src.charting.common import train
from src.charting.common.calib_tuning import best_folders
from src.charting.common.crossval import run_config
from src.charting.common.data import ROOT
from src.charting.common.scaling import one_size
from src.charting.common.tuning import run_jobs, short, visible_gpus

OUT = ROOT / "results" / "final"
OPTUNA = ROOT / "results" / "optuna"


def choose(scene, model=None, out=OUT, root=OPTUNA):
    """{model, run, waypoints, cv} of the scene: from its file if it is there, otherwise the best of the cross validation."""
    f = out / f"{scene}.json"
    if f.exists():
        c = json.loads(f.read_text())
        if model not in (None, c["model"]):
            raise SystemExit(f"{f}: {c['model']} is already chosen for {scene}")
        return c
    runs = {r.parent.name: r for r in best_folders(f"{scene}_lawn", root=root)}
    cv = {m: json.loads((r / "cv" / "cv.json").read_text())["median"] for m, r in runs.items() if (r / "cv" / "cv.json").exists()}
    missing = sorted(set(runs) - set(cv))
    if not runs or (missing and model is None):
        raise SystemExit(f"{scene}: " + (f"no cross validation yet for {', '.join(missing)}" if runs else "no study of the tuning yet"))
    model = model or min(cv, key=cv.get)
    if model not in runs:
        raise SystemExit(f"{scene}: no study for {model}, there are {', '.join(runs)}")
    wp = json.loads((runs[model] / "config.json").read_text())["waypoints"]
    return dict(model=model, run=str(short(runs[model])), waypoints=wp, cv=cv)


def trajectories(scene, main):
    """(scenario, waypoints) of every flight of the scene, the one of the tuning first."""
    from src.scene.layout import make
    z = np.load(make(f"{scene}_lawn"))
    named = [k for k in z.files if k not in ("sources", "heights", "waypoints")]
    lawn = [main] + [w for w in ["lawn20x20"] if w != main] + named
    return [(f"{scene}_lawn", w) for w in lawn] + [(f"{scene}_circle", "all"), (f"{scene}_circle100", "all")]


def final_config(run, scenario, waypoints, test=False):
    cfg = run_config(run, test)                                       # with the calibration network chosen for the model
    return dict(cfg, scenario=scenario, waypoints=waypoints, eval_set="val" if test else "test", name="final", tuned_in=str(short(run)))


def plan(scene, all_models=False, model=None, root=OPTUNA):
    """The choice and [(run, scenario, waypoints)] to train."""
    c = choose(scene, model, root=root)
    best = ROOT / c["run"]
    jobs = [(best, sc, w) for sc, w in trajectories(scene, c["waypoints"])]
    if all_models:
        jobs += [(r, f"{scene}_lawn", c["waypoints"]) for r in best_folders(f"{scene}_lawn", root=root) if r.parent.name != c["model"]]
    return c, jobs


def folder(run, scenario, waypoints, out=OUT):
    cfg = json.loads((run / "config.json").read_text())
    return out / scenario / waypoints / f"{cfg['pipeline']}_{cfg['model']['head']}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", choices=("plain", "rural", "urbandlr"))
    ap.add_argument("--all-models", action="store_true", help="also the other models, on the serpentine of the tuning")
    ap.add_argument("--model", default=None, help="instead of the best of the cross validation, e.g. feat_gru")
    ap.add_argument("--list", action="store_true", help="only print what will be trained")
    ap.add_argument("--run", type=Path, help="one network: folder with the hyperparameters, with --scenario and --waypoints")
    ap.add_argument("--scenario")
    ap.add_argument("--waypoints")
    ap.add_argument("--test", action="store_true", help="with --run: 100 steps, errors on the val sources")
    a = ap.parse_args()
    if a.run:
        if not (a.scenario and a.waypoints):
            ap.error("--run needs --scenario and --waypoints")
        run = a.run.resolve()
        cfg = final_config(run, a.scenario, a.waypoints, a.test)
        d = folder(run, a.scenario, a.waypoints, ROOT / "results" / "final_test" if a.test else OUT)
        d.mkdir(parents=True, exist_ok=True)
        one_size(cfg, train.load(a.scenario, cfg), d)
        return
    if not a.scene:
        ap.error("--scene or --run")
    c, jobs = plan(a.scene, a.all_models, a.model)
    print(f"{a.scene}: chosen {c['model']} ({c['run']}), median in the cross validation "
          + ", ".join(f"{m} {v:.2f}" for m, v in sorted(c["cv"].items(), key=lambda x: x[1])))
    todo = [j for j in jobs if not (folder(*j) / "metrics.json").exists()]
    if a.list:
        for r, sc, w in jobs:
            print(f"  {sc:20s} {w:10s} {r.parent.name:10s} {'to do' if (r, sc, w) in todo else 'done'}")
        return
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{a.scene}.json").write_text(json.dumps(c, indent=2))
    print(f"{len(todo)} of {len(jobs)} networks to train, GPU {visible_gpus() or 'none'}", flush=True)
    for j in todo:
        folder(*j).mkdir(parents=True, exist_ok=True)
    bad = run_jobs([(f"{sc} {w} {r.parent.name}", ["--run", r, "--scenario", sc, "--waypoints", w], folder(r, sc, w) / "job.out")
                    for r, sc, w in todo], "src.charting.common.final")
    if bad:
        raise SystemExit("some networks failed: the same command tries them again")


if __name__ == "__main__":
    main()
