"""
Every model of a scene on every trajectory of the scene, with the hyperparameters that the tuning found on the serpentine
(no new tuning): a network trained again from zero for each trajectory. The trajectories are those of MUSIC4 (the
serpentine, lawn40x40 and the named subsets, at 20 m and at 100 m) plus the ablation on the number of waypoints at 20 m
(thin<k>, src/common/waypoints.py; a level equal to another trajectory is not repeated).

Two uses:
--val    before the choice: trained on the train sources, errors on the val sources, in results/trajectories/. The choice
         (one model, or one per kind of trajectory) is made on these and on the cross validation.
default  the final models, the only place where the test sources are used: trained on train + val, errors on the test
         sources, in results/final/. Computing them is not looking at them: they can run before the choice, and only
         those of the chosen models are read afterwards.

    python -m src.charting.common.final --scene rural --all-models --val --list     what will be trained
    python -m src.charting.common.final --scene rural --all-models --val            the 8 models on every trajectory, val
    python -m src.charting.common.final --scene rural --all-models                  the same on the test sources
    python -m src.charting.common.final --scene rural                               the chosen model (choice.py) on every trajectory
    python -m src.charting.common.final --scene rural --supervised                  also the supervised reference, on every trajectory
    python -m src.charting.common.final --run <folder> --scenario plain_lawn --waypoints half --test        a short try

The calibration network of a model is the one chosen by calib_tuning.py (validation.sh), so --all-models waits for it.
One network at a time on every visible GPU; the same command again does what is missing (a network resumes from its
save, scaling.one_size).

Output in results/final/ or results/trajectories/<scenario>/<waypoints>/<pipeline>_<head>/ (or supervised_<pipeline>_<head>/):
the same files as a trial of the tuning.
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
from src.charting.common.tuning import load as tuning_config, run_jobs, short, visible_gpus

OUT = ROOT / "results" / "final"
VAL = ROOT / "results" / "trajectories"


def trajectories(scene, main):
    """(scenario, waypoints) of every flight of the scene, the one of the tuning first: every flight at 20 m, then the same
    at 100 m (lawn100 has the nodes and the named subsets of lawn), then the levels of the ablation at 20 m that are not
    already among them."""
    from src.common.waypoints import select, thin_levels
    from src.scene.layout import make
    z = np.load(make(f"{scene}_lawn"))
    named = [k for k in z.files if k not in ("sources", "heights", "waypoints")]
    lawn = [main] + [w for w in ["lawn20x20", "lawn40x40"] if w != main] + named
    q, sc = z["waypoints"], f"{scene}_lawn"
    seen = [set(select(q, w, sc).tolist()) for w in lawn]
    thin = [w for w in thin_levels(q) if set(select(q, w, sc).tolist()) not in seen]
    return [(f"{scene}_lawn", w) for w in lawn] + [(f"{scene}_lawn100", w) for w in lawn] + [(f"{scene}_lawn", w) for w in thin]


def final_config(run, scenario, waypoints, test=False, val=False):
    cfg = run_config(run, test)                                       # with the calibration network chosen for the model
    return dict(cfg, scenario=scenario, waypoints=waypoints, eval_set="val" if test or val else "test", name="final",
                tuned_in=str(short(run)))


def plan(scene, all_models=False, sup=False, file=choice.FILE, root=choice.OPTUNA, sup_root=supervised.OUT):
    """The choice (None if not needed) and [(run, scenario, waypoints)] to train. all_models: the best trial of every
    study of the scene, no choice needed unless sup."""
    if all_models and not sup:
        runs = best_folders(f"{scene}_lawn", root=root)
        if not runs:
            raise SystemExit(f"{scene}: no study of the tuning yet")
        wp = tuning_config()["waypoints"][f"{scene}_lawn"]
        return None, [(r, sc, w) for r in runs for sc, w in trajectories(scene, wp)]
    c = choice.load(file)
    if scene not in c["scenes"]:
        raise SystemExit(f"{scene}: the choice was made only for {', '.join(c['scenes'])}")
    best, wp = ROOT / c["scenes"][scene]["run"], c["scenes"][scene]["waypoints"]
    jobs = [(best, sc, w) for sc, w in trajectories(scene, wp)]
    if all_models:
        jobs += [(r, sc, w) for r in best_folders(f"{scene}_lawn", root=root) if r.parent.name != c["model"]
                 for sc, w in trajectories(scene, wp)]
    if sup:
        runs = best_folders(f"{scene}_lawn", c["model"], sup_root)
        if not runs:
            raise SystemExit(f"{scene}: no supervised study of {c['model']} yet (tuning --scenario {scene}_lawn --supervised)")
        jobs += [(runs[0], sc, w) for sc, w in trajectories(scene, wp)]
    return c, jobs


def folder(run, scenario, waypoints, out=OUT):
    cfg = json.loads((run / "config.json").read_text())
    return out / scenario / waypoints / f"{'supervised_' if supervised.is_supervised(cfg) else ''}{cfg['pipeline']}_{cfg['model']['head']}"


def part(jobs, k, n):
    """Part k of n of the networks of a scene, fixed by their place in the whole list (not by what is still to do), so
    that n jobs can run side by side without ever taking the same network, whatever each one has finished."""
    if not 0 <= k < n:
        raise ValueError(f"part {k} of {n}")
    return jobs[k::n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", choices=("plain", "rural", "urbandlr"))
    ap.add_argument("--all-models", action="store_true", help="the best trial of every study, on every trajectory")
    ap.add_argument("--val", action="store_true", help="trained on the train sources, errors on the val sources (before the choice)")
    ap.add_argument("--supervised", action="store_true", help="also the supervised reference, on every trajectory")
    ap.add_argument("--list", action="store_true", help="only print what will be trained")
    ap.add_argument("--run", type=Path, help="one network: folder with the hyperparameters, with --scenario and --waypoints")
    ap.add_argument("--scenario")
    ap.add_argument("--waypoints")
    ap.add_argument("--test", action="store_true", help="with --run: 100 steps, errors on the val sources")
    ap.add_argument("--part", type=int, default=0, help="with --parts: which part of the networks this job trains")
    ap.add_argument("--parts", type=int, default=1, help="split the networks of the scene among this many jobs")
    a = ap.parse_args()
    if a.run:
        if not (a.scenario and a.waypoints):
            ap.error("--run needs --scenario and --waypoints")
        run = a.run.resolve()
        cfg = final_config(run, a.scenario, a.waypoints, a.test, a.val)
        d = folder(run, a.scenario, a.waypoints, ROOT / "results" / "final_test" if a.test else VAL if a.val else OUT)
        d.mkdir(parents=True, exist_ok=True)
        one_size(cfg, train.load(a.scenario, cfg), d)
        return
    if not a.scene:
        ap.error("--scene or --run")
    c, jobs = plan(a.scene, a.all_models, a.supervised)
    jobs = part(jobs, a.part, a.parts)
    out = VAL if a.val else OUT
    missing = sorted({short(r) for r, _, _ in jobs if not (r / "calibration.json").exists()}) if a.all_models else []
    print(f"{a.scene}: " + (f"{c['model']}, hyperparameters of {c['scenes'][a.scene]['run']}" if c else "every model")
          + f", errors on the {'val' if a.val else 'test'} sources -> {short(out)}")
    name = lambda r, sc, w: folder(r, sc, w).name                     # noqa: E731
    todo = [j for j in jobs if not (folder(*j, out) / "metrics.json").exists()]
    if a.list:
        for r, sc, w in jobs:
            print(f"  {sc:20s} {w:10s} {name(r, sc, w):20s} {'to do' if (r, sc, w) in todo else 'done'}")
        print(f"{len(todo)} of {len(jobs)} to do" + (f"; no calibration network yet (validation.sh) for {len(missing)} models" if missing else ""))
        return
    if missing:
        raise SystemExit("no calibration network chosen yet (validation.sh) for " + ", ".join(map(str, missing)))
    print(f"{len(todo)} of {len(jobs)} networks to train" + (f" (part {a.part} of {a.parts})" if a.parts > 1 else "")
          + f", GPU {visible_gpus() or 'none'}", flush=True)
    for j in todo:
        folder(*j, out).mkdir(parents=True, exist_ok=True)
    v = ["--val"] if a.val else []
    bad = run_jobs([(f"{sc} {w} {name(r, sc, w)}", ["--run", r, "--scenario", sc, "--waypoints", w, *v], folder(r, sc, w, out) / "job.out")
                    for r, sc, w in todo], "src.charting.common.final")
    if bad:
        raise SystemExit("some networks failed: the same command tries them again")


if __name__ == "__main__":
    main()
