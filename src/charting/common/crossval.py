"""
Cross validation of a model already chosen: its network is trained again from zero 8 times, each time without one eighth of
the train and val sources, and the error is measured on the sources left out. In the end every train and val source has an
error from a network that never saw it. The folds are the same for every model of a scenario, so the errors can be compared
source by source (paired bootstrap). With 8 folds a network trains on 70% of all the sources, as in the tuning; the test
sources are never used.

    python -m src.charting.common.crossval results/charting/plain_circle/feat/half_array_gru_M_s0      one or more runs
    python -m src.charting.common.crossval --best [--scenario rural_lawn] [--model feat_gru]           the best trials
    python -m src.charting.common.crossval --best --supervised [--scenario rural_lawn]                 the supervised reference

The hyperparameters are those of the run; the calibration network is the one in its calibration.json (calib_tuning.py), if
there is one. One fold at a time on every visible GPU; the same command again does only the folds that are missing.

Output in <run>/cv/: fold_<k>.npz (errors of the sources left out), then cv.npz (all of them) and cv.json (metrics).
A fold saves its training every 30 minutes (fold_<k>_resume.pt, removed at the end), so a job stopped by its time limit
goes on from there.
--test: 2 folds of 100 steps in <run>/cv_test/, only to see that everything works.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from src.charting.common import supervised, train
from src.charting.common.calib_tuning import best_folders
from src.charting.common.tuning import OUT, RESUME_EVERY, run_jobs, short, visible_gpus
from src.metrics.metrics import STATS, loc_stats

FOLDS = 8


def folds(trainval, n=FOLDS):
    """The sources of every fold, the same for every model."""
    return [np.sort(f) for f in np.array_split(np.random.default_rng(0).permutation(np.sort(trainval)), n)]


def run_config(folder, test=False):
    cfg = json.loads((folder / "config.json").read_text())
    if cfg["eval_set"] != "val":
        raise ValueError(f"{folder}: the model was trained with the val sources")
    f = folder / "calibration.json"
    if f.exists():
        cfg = train.merge(cfg, {"calib": {"net": json.loads(f.read_text())["net"]}})
    return train.merge(cfg, {"train": {"steps": 100}}) if test else cfg


def one_fold(cfg, data, k, out, n=FOLDS, device=None):
    """Training without fold k, errors on its sources."""
    trainval = np.r_[data["split"]["train"], data["split"]["val"]]
    left = folds(trainval, n)[k]
    split = dict(train=np.setdiff1d(trainval, left), val=left)
    log = train.Log(out / f"fold_{k}.log")
    res = train.Resume(out / f"fold_{k}_resume.pt", RESUME_EVERY)
    Z, _, info = train.fit(cfg, data["X"], data["mask"], data["pos"], split, log, device, data["cols"], scale=data["scale"],
                           resume=res)
    met, err = train.evaluate(Z, data["pos"], split, data["mask"], cfg, device)
    log(f"fold {k + 1} of {n}: median {met['median']:.2f}  p90 {met['p90']:.2f}  MAE {met['mae']:.2f} m  |  {info['train_s']:.0f} s")
    tmp = out / f".fold_{k}.npz"
    np.savez(tmp, ids=err["ids"], e3d=err["e3d"], n=n)
    tmp.rename(out / f"fold_{k}.npz")
    res.remove()


def collect(out, n, cfg):
    """All the folds together, if none is missing: metrics over the sources, mean over the draws of the known sources."""
    fs = [out / f"fold_{k}.npz" for k in range(n)]
    if not all(f.exists() for f in fs):
        return None
    z = [np.load(f) for f in fs]
    ids, e = np.concatenate([x["ids"] for x in z]), np.concatenate([x["e3d"] for x in z], axis=1)
    o = np.argsort(ids)
    st = [loc_stats(x) for x in e]
    per_fold = [float(np.mean(np.median(x["e3d"], axis=1))) for x in z]
    met = dict(n=len(ids), folds=n, **{k: float(np.mean([s[k] for s in st])) for k in STATS}, fold_median=per_fold,
               fold_mean=float(np.mean(per_fold)), fold_std=float(np.std(per_fold, ddof=1)), net=cfg["calib"].get("net"))
    np.savez(out / "cv.npz", ids=ids[o], e3d=e[:, o])
    (out / "cv.json").write_text(json.dumps(met, indent=2))
    return met


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="*", type=Path)
    ap.add_argument("--best", action="store_true", help="best trial of every study of the tuning")
    ap.add_argument("--scenario", default=None, help="with --best: only this scenario")
    ap.add_argument("--model", default=None, help="with --best: only this model, e.g. feat_gru")
    ap.add_argument("--supervised", action="store_true", help="with --best: the studies of the supervised reference")
    ap.add_argument("--test", action="store_true", help="2 folds of 100 steps")
    ap.add_argument("--fold", type=int, default=None, help=argparse.SUPPRESS)
    a = ap.parse_args()
    n, name = (2, "cv_test") if a.test else (FOLDS, "cv")
    if a.fold is not None:                                            # one job, started below
        cfg = run_config(a.runs[0], a.test)
        one_fold(cfg, train.load(cfg["scenario"], cfg), a.fold, a.runs[0] / name, n)
        return
    runs = a.runs + (best_folders(a.scenario, a.model, supervised.OUT if a.supervised else OUT) if a.best else [])
    if not runs:
        raise SystemExit("no run: give the folders, or --best after the tuning")
    runs = [r.resolve() for r in runs]
    for r in runs:
        (r / name).mkdir(exist_ok=True)
    jobs = [(r, k) for r in runs for k in range(n) if not (r / name / f"fold_{k}.npz").exists()]
    print(f"{len(runs)} models, {len(jobs)} folds to do, GPU {visible_gpus() or 'none'}", flush=True)
    bad = run_jobs([(f"{short(r)} fold {k + 1} of {n}", [r, "--fold", k, *(["--test"] if a.test else [])], r / name / f"fold_{k}.out")
                    for r, k in jobs], "src.charting.common.crossval")
    for r in runs:
        m = collect(r / name, n, run_config(r, a.test))
        if m:
            print(f"{short(r)}: {m['n']} sources, "
                  + "  ".join(f"{k} {m[k]:.2f}" for k in STATS) + f" m  |  median per fold {m['fold_mean']:.2f} +- {m['fold_std']:.2f}")
    if bad:
        raise SystemExit("some folds failed: the same command tries them again")


if __name__ == "__main__":
    main()
