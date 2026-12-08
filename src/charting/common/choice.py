"""
One architecture (pipeline and head) for all the scenes, chosen with the cross validation (crossval.py) and approved by hand.
The hyperparameters stay those that the tuning found in every scene.

    python -m src.charting.common.choice                                the tables and the proposal, nothing is written
    python -m src.charting.common.choice --approve feat_gru             this one (the proposal or another) is the choice
    python -m src.charting.common.choice --scenes plain rural           without the scenes that are not ready

All the metrics count, the tails too: median, p90, p95, RMSE and MAE. In every scene each metric of a model is divided by the
lowest one of that scene; the score of a model is the mean of these ratios over the metrics and the scenes (1.00: the best
everywhere, 1.10: on average 10% worse than the best). In this way every scene and every metric count the same, with metres the
scene with the largest errors would decide alone. Only the models with a study in every scene can be chosen.
The choice is in results/final/choice.json and does not change afterwards: final.py and the supervised reference read it.
"""
import argparse
import json

import numpy as np

from src.charting.common.calib_tuning import best_folders
from src.charting.common.data import ROOT
from src.metrics.metrics import STATS

SCENES = ("plain", "rural", "urbandlr")
OPTUNA = ROOT / "results" / "optuna"
FILE = ROOT / "results" / "final" / "choice.json"


def found(scenes=SCENES, root=OPTUNA):
    """runs[scene][model]: folder of the best trial; cv[scene][model]: metrics of the cross validation, where complete."""
    runs = {s: {r.parent.name: r for r in best_folders(f"{s}_lawn", root=root)} for s in scenes}
    cv = {s: {m: {k: v for k, v in json.loads((r / "cv" / "cv.json").read_text()).items() if k in STATS}
              for m, r in rs.items() if (r / "cv" / "cv.json").exists()} for s, rs in runs.items()}
    return runs, cv


def scores(cv):
    """{model: {score, <metric>: mean ratio over the scenes, <scene>: mean ratio over the metrics, first: times it is the best}},
    the best first, for the models that have a cross validation in every scene."""
    models = sorted(set.intersection(*(set(v) for v in cv.values()))) if cv else []
    if not models:
        return {}
    e = np.array([[[cv[s][m][k] for k in STATS] for s in cv] for m in models])                # (model, scene, metric)
    r = e / e.min(0)
    out = {m: dict(score=float(x.mean()), **dict(zip(STATS, x.mean(0).tolist())), **dict(zip(cv, x.mean(1).tolist())), first=int((x == 1).sum()))
           for m, x in zip(models, r)}
    return dict(sorted(out.items(), key=lambda x: (x[1]["score"], x[0])))


def choose(scenes=SCENES, model=None, root=OPTUNA):
    """The proposal, or the given model."""
    runs, cv = found(scenes, root)
    empty = [s for s in scenes if not runs[s]]
    if empty:
        raise SystemExit(f"no study of the tuning yet for {', '.join(empty)} (--scenes to leave it out)")
    everywhere = set.intersection(*(set(v) for v in runs.values()))
    missing = [f"{s} {m}" for s in scenes for m in sorted(everywhere) if m not in cv[s]]
    if missing:
        raise SystemExit(f"cross validation not complete yet: {', '.join(missing)}")
    if not everywhere:
        raise SystemExit("no model has a study in every scene")
    sc = scores(cv)
    model = model or next(iter(sc))
    if model not in everywhere:
        raise SystemExit(f"{model}: it needs a study in every scene, there are {', '.join(sorted(everywhere))}")
    rel = lambda r: str(r.relative_to(ROOT) if r.is_relative_to(ROOT) else r)               # noqa: E731
    return dict(model=model, proposed=next(iter(sc)), scores=sc, cv=cv, scenes={
        s: dict(run=rel(runs[s][model]), waypoints=json.loads((runs[s][model] / "config.json").read_text())["waypoints"]) for s in scenes})


def load(file=FILE):
    if not file.exists():
        raise SystemExit("the architecture is not chosen yet: python -m src.charting.common.choice")
    return json.loads(file.read_text())


def show(cv):
    """Metrics of every scene, then the scores."""
    for s, v in cv.items():
        print(f"\n{s}, cross validation [m]\n{'model':10s}" + "".join(f"{k:>9s}" for k in STATS))
        for m in sorted(v, key=lambda m: v[m]["median"]):
            print(f"{m:10s}" + "".join(f"{v[m][k]:9.2f}" for k in STATS))
    sc = scores(cv)
    if sc:
        cols = ["score", *STATS, *cv]
        print(f"\nhow much larger than the best of the scene (1.00: the best everywhere); first: times it is the best out of {len(STATS) * len(cv)}")
        print(f"{'model':10s}" + "".join(f"{k:>9s}" for k in [*cols, "first"]))
        for m, x in sc.items():
            print(f"{m:10s}" + "".join(f"{x[k]:9.3f}" for k in cols) + f"{x['first']:9d}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", nargs="+", choices=SCENES, default=SCENES)
    ap.add_argument("--approve", metavar="MODEL", default=None, help="write the choice, e.g. feat_gru; without it only the proposal is shown")
    a = ap.parse_args()
    show(found(a.scenes)[1])
    print()
    if FILE.exists():
        old = load()
        print(f"already chosen for {', '.join(old['scenes'])}: {old['model']}")
        if a.approve not in (None, old["model"]):
            raise SystemExit(f"to choose again move {FILE} away")
        return
    c = choose(a.scenes, a.approve)
    if a.approve is None:
        print(f"proposal: {c['model']}. Nothing is written; to approve it:\n    python -m src.charting.common.choice --approve {c['model']}"
              + (f" --scenes {' '.join(a.scenes)}" if tuple(a.scenes) != SCENES else ""))
        return
    FILE.parent.mkdir(parents=True, exist_ok=True)
    FILE.write_text(json.dumps(c, indent=2))
    print(f"chosen for {', '.join(a.scenes)}: {c['model']}" + ("" if c["model"] == c["proposed"] else f" (the proposal was {c['proposed']})"))


if __name__ == "__main__":
    main()
