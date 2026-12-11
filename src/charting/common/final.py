"""
Final models, the only place where the test sources are used. The architecture is the same for every scene, chosen before
with the cross validation (choice.py). It is trained again from zero on the train and val sources with the hyperparameters that
the tuning found in that scene, on the serpentine of the tuning and on every other trajectory of the scene (no new tuning),
and measured on the test sources.

    python -m src.charting.common.final --scene rural --list              what will be trained
    python -m src.charting.common.final --scene rural                     the chosen model on every trajectory
    python -m src.charting.common.final --scene rural --all-models        also the other models, on the serpentine only
    python -m src.charting.common.final --scene rural --supervised        also the supervised reference, on every trajectory
    python -m src.charting.common.final --run <folder> --scenario plain_lawn --waypoints half --test        a short try

One network at a time on every visible GPU; the same command again does what is missing.

Output in results/final/<scenario>/<waypoints>/<pipeline>_<head>/ (or supervised_<pipeline>_<head>/): the same files as a
trial of the tuning.
--test: 100 steps, train sources only, errors on the val sources, in results/final_test/ (the test sources are not touched).
"""
import argparse
import json
from pathlib import Path

import numpy as np

from src.charting.common import choice, supervised, train
from src.charting.common.calib_tuning import best_folders
from src.charting.common.crossval import run_config
from src.charting.common.data import ROOT
from src.charting.common.scaling import one_size
from src.charting.common.tuning import run_jobs, short, visible_gpus

OUT = ROOT / "results" / "final"


def trajectories(scene, main):
    """(scenario, waypoints) of every flight of the scene, the one of the tuning first: every flight at 20 m, then the same
    at 100 m (lawn100 has the nodes and the named subsets of lawn)."""
    from src.scene.layout import make
    z = np.load(make(f"{scene}_lawn"))
    named = [k for k in z.files if k not in ("sources", "heights", "waypoints")]
    lawn = [main] + [w for w in ["lawn20x20", "lawn40x40"] if w != main] + named
    return [(f"{scene}_lawn", w) for w in lawn] + [(f"{scene}_lawn100", w) for w in lawn]


def final_config(run, scenario, waypoints, test=False):
    cfg = run_config(run, test)                                       # with the calibration network chosen for the model
    return dict(cfg, scenario=scenario, waypoints=waypoints, eval_set="val" if test else "test", name="final", tuned_in=str(short(run)))


def plan(scene, all_models=False, sup=False, file=choice.FILE, root=choice.OPTUNA, sup_root=supervised.OUT):
    """The choice and [(run, scenario, waypoints)] to train."""
    c = choice.load(file)
    if scene not in c["scenes"]:
        raise SystemExit(f"{scene}: the choice was made only for {', '.join(c['scenes'])}")
    best, wp = ROOT / c["scenes"][scene]["run"], c["scenes"][scene]["waypoints"]
    jobs = [(best, sc, w) for sc, w in trajectories(scene, wp)]
    if all_models:
        jobs += [(r, f"{scene}_lawn", wp) for r in best_folders(f"{scene}_lawn", root=root) if r.parent.name != c["model"]]
    if sup:
        runs = best_folders(f"{scene}_lawn", c["model"], sup_root)
        if not runs:
            raise SystemExit(f"{scene}: no supervised study of {c['model']} yet (tuning --scenario {scene}_lawn --supervised)")
        jobs += [(runs[0], sc, w) for sc, w in trajectories(scene, wp)]
    return c, jobs


def folder(run, scenario, waypoints, out=OUT):
    cfg = json.loads((run / "config.json").read_text())
    return out / scenario / waypoints / f"{'supervised_' if supervised.is_supervised(cfg) else ''}{cfg['pipeline']}_{cfg['model']['head']}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", choices=("plain", "rural", "urbandlr"))
    ap.add_argument("--all-models", action="store_true", help="also the other models, on the serpentine of the tuning")
    ap.add_argument("--supervised", action="store_true", help="also the supervised reference, on every trajectory")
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
    c, jobs = plan(a.scene, a.all_models, a.supervised)
    print(f"{a.scene}: {c['model']}, hyperparameters of {c['scenes'][a.scene]['run']}")
    name = lambda r, sc, w: folder(r, sc, w).name                     # noqa: E731
    todo = [j for j in jobs if not (folder(*j) / "metrics.json").exists()]
    if a.list:
        for r, sc, w in jobs:
            print(f"  {sc:20s} {w:10s} {name(r, sc, w):20s} {'to do' if (r, sc, w) in todo else 'done'}")
        return
    print(f"{len(todo)} of {len(jobs)} networks to train, GPU {visible_gpus() or 'none'}", flush=True)
    for j in todo:
        folder(*j).mkdir(parents=True, exist_ok=True)
    bad = run_jobs([(f"{sc} {w} {name(r, sc, w)}", ["--run", r, "--scenario", sc, "--waypoints", w], folder(r, sc, w) / "job.out")
                    for r, sc, w in todo], "src.charting.common.final")
    if bad:
        raise SystemExit("some networks failed: the same command tries them again")


if __name__ == "__main__":
    main()
