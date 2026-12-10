"""
Builds notebooks/05_tuning.ipynb (run from the repo root: python notebooks/make/make_05_tuning.py).
Edit the cells here, not in the notebook: the notebook is rewritten every time. One figure per cell.
"""
import json
from pathlib import Path


def when(cond, missing, code):
    """A cell that says what is missing instead of failing."""
    body = "\n".join("    " + x if x else x for x in code.strip("\n").split("\n"))
    return f"if not ({cond}):\n    print({missing!r})\nelse:\n{body}"


CELLS = [
    ("md", r"""
# 05 Tuning
The studies of the hyperparameter tuning (`src/charting/common/tuning.py`, rules in `experiments/tuning.json`): one per scenario,
pipeline (`csi`, `feat`) and head (`mlp`, `gru`, `lstm`, `tf`). A trial is one trained network; the study looks for the lowest median
3D error on the validation sources. The test sources are never used here.

The studies are read from `results/optuna/<scenario>/<pipeline>_<head>/` at every *Run All*, also while they are running; a study that
is not there yet is skipped. MUSIC4 on the same validation sources and waypoints is the reference.

1. **Progress**: trials completed, stopped early and still running, best error so far.
2. **How the error goes down** with the trials.
3. **Best trial** of every study: errors, size of the network, hyperparameters (marked when they are at the border of the space).
4. **Error distribution** of the best trials.
5. **Which hyperparameters matter**, and how the error changes with them.

With `STUDIES = "supervised"` in the next cell the notebook shows the studies of the supervised reference (`supervised.py`) instead.

Figures and tables are saved in `results/report/tuning/` (`tuning_supervised/` for the supervised reference).
"""),
    ("code", r"""
import os, sys, json
from pathlib import Path
ROOT = Path.cwd()
while not (ROOT / "src").is_dir() and ROOT != ROOT.parent:
    ROOT = ROOT.parent
os.chdir(ROOT); sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import optuna
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
from IPython.display import display

from src.metrics.metrics import STATS, loc_stats

STUDIES = "optuna"                                                          # "optuna" (triplets) or "supervised"
DIR = ROOT / "results" / STUDIES
OUT = ROOT / "results" / "report" / ("tuning" if STUDIES == "optuna" else "tuning_supervised")
OUT.mkdir(parents=True, exist_ok=True)
PIPES, HEADS = ("csi", "feat"), ("mlp", "gru", "lstm", "tf")
COL = dict(mlp="#0072b2", gru="#d55e00", lstm="#009e73", tf="#cc79a7")      # colour: head
LS = dict(csi="--", feat="-")                                               # line: pipeline
STATE = optuna.trial.TrialState
optuna.logging.set_verbosity(optuna.logging.ERROR)
pd.set_option("display.width", 250, "display.max_columns", 50)

STUDY, RULES = {}, {}                                                       # (scenario, pipeline, head)
for f in sorted(DIR.glob("*/*/study.log")):
    k = (f.parent.parent.name, *f.parent.name.split("_"))
    store = optuna.storages.JournalStorage(optuna.storages.journal.JournalFileBackend(str(f)))
    STUDY[k] = optuna.load_study(study_name="study", storage=store)
    RULES[k] = json.loads((f.parent / "tuning.json").read_text())
SCEN = sorted({k[0] for k in STUDY})
TRIALS = {k: s.trials for k, s in STUDY.items()}
DONE = {k: [t for t in ts if t.state == STATE.COMPLETE] for k, ts in TRIALS.items()}
BEST = {k: min(ts, key=lambda t: t.value) for k, ts in DONE.items() if ts}


def music_errors(sc):
    # 3D errors of MUSIC4 on the validation sources with the waypoints of the tuning (NaN: not localized)
    wp = next(r["waypoints"] for k, r in RULES.items() if k[0] == sc)
    f = ROOT / "results" / "music"
    f = next((x for x in (f / f"{sc}_val_{wp}.npz", f / f"{sc}_val.npz") if x.exists()), None)
    if f is None:
        return None
    z = np.load(f)
    used = np.isfinite(z["phi"]).any(0).sum()
    W = next((np.load(d)["keep"].size for k in BEST if k[0] == sc for d in [DIR / sc / f"{k[1]}_{k[2]}" / f"trial_{BEST[k].number:03d}" / "errors.npz"] if d.exists()), None)
    if W is not None and used > W:                                          # run with other waypoints
        return None
    return np.linalg.norm(z["est"] - z["true"], axis=1)


MUSIC = {sc: music_errors(sc) for sc in SCEN}


def save(fig, name):
    fig.savefig(OUT / name, dpi=150, facecolor="white", bbox_inches="tight")


def plain_log(a):
    a.set_major_locator(LogLocator(subs=(1, 2, 5)))
    a.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    a.set_minor_formatter(NullFormatter())


NAME = dict(lr="learning rate", wd="weight decay", drop="dropout", act="activation", nf="filters", ro="waypoint summary",
            kt="delay kernel", hh="mlp neurons", nl="mlp layers", hg="rnn memory", gl="rnn layers", dm="tf width", tl="tf layers", pool="tf output")


def short(p):
    return NAME.get(p.split(".")[-1], p.split(".")[-1])


def fmt(v):
    return f"{v:.2g}" if isinstance(v, float) else v


print(f"{len(STUDY)} studies: " + ", ".join(f"{sc} {sum(k[0] == sc for k in STUDY)}" for sc in SCEN) if STUDY else f"no study yet in {DIR}")
"""),
    ("md", r"""
## 1. Progress
`stopped`: the trial was worse than the median of the others at half or three quarters of its training, or its training diverged.
`no memory`: the network did not fit in the GPU (counted among the stopped ones). `broken`: interrupted with its job and started again
as a new trial.
"""),
    ("code", when("STUDY", "no study yet", r"""
rows = []
for k, ts in TRIALS.items():
    n = lambda s: sum(t.state == s for t in ts)
    hours = sum((t.datetime_complete - t.datetime_start).total_seconds() for t in ts if t.datetime_complete and t.datetime_start) / 3600
    rows.append(dict(scenario=k[0], pipeline=k[1], head=k[2], completed=n(STATE.COMPLETE), stopped=n(STATE.PRUNED),
                     no_memory=sum(bool(t.user_attrs.get("oom")) for t in ts), running=n(STATE.RUNNING), broken=n(STATE.FAIL),
                     GPU_hours=round(hours, 1), best_median=round(BEST[k].value, 2) if k in BEST else np.nan,
                     best_trial=BEST[k].number if k in BEST else -1))
PROGRESS = pd.DataFrame(rows)
PROGRESS.to_csv(OUT / "progress.csv", index=False)
display(PROGRESS.style.format(precision=2).hide(axis="index"))
""")),
    ("md", r"""
## 2. How the error goes down
Lowest median error found after each trial (completed or stopped, in the order they ended). The grey band is the Sobol part, where the
hyperparameters are spread evenly over the space; after it the sampler learns from the results.
"""),
    ("code", when("BEST", "no completed trial yet", r"""
fig, axes = plt.subplots(1, len(SCEN), figsize=(5.2 * len(SCEN), 4.4), squeeze=False)
for ax, sc in zip(axes[0], SCEN):
    for k in [k for k in BEST if k[0] == sc]:
        ts = sorted((t for t in TRIALS[k] if t.state in (STATE.COMPLETE, STATE.PRUNED)), key=lambda t: t.datetime_complete)
        v = np.minimum.accumulate([t.value if t.state == STATE.COMPLETE else np.inf for t in ts])
        x = np.arange(1, len(v) + 1)[np.isfinite(v)]
        ax.step(x, v[np.isfinite(v)], where="post", color=COL[k[2]], ls=LS[k[1]], lw=1.6, label=f"{k[1]} {k[2]}")
    ax.axvspan(0, next(r["sobol"] for k, r in RULES.items() if k[0] == sc), color="0.92", zorder=0)
    if MUSIC[sc] is not None:
        ax.axhline(np.nanmedian(MUSIC[sc]), color="k", ls=":", lw=1.2, label="MUSIC4 (localized sources)")
    ax.set(yscale="log", title=sc, xlabel="ended trials"); plain_log(ax.yaxis); ax.grid(True, which="both", alpha=0.3); ax.set_xlim(left=0)
axes[0, 0].set_ylabel("best median 3D error [m]")
h = {l: a for ax in axes[0] for a, l in zip(*ax.get_legend_handles_labels())}
fig.legend(h.values(), h.keys(), loc="upper center", ncol=5, fontsize=8, bbox_to_anchor=(0.5, 0.0), frameon=False)
plt.tight_layout(); save(fig, "progress.png"); plt.show()
""")),
    ("md", r"""
## 3. Best trial of every study
Errors on the validation sources, mean over the 3 draws of the known sources. The best of 50 trials on the same sources is a little
optimistic: the comparison between the models is in `06_validation`. MUSIC4: only the sources it localizes, their share in `localized`.
"""),
    ("code", when("BEST", "no completed trial yet", r"""
rows = []
for k, t in BEST.items():
    a = t.user_attrs
    rows.append(dict(scenario=k[0], model=f"{k[1]} {k[2]}", **{s: a[s] for s in STATS}, tw=a["tw"], ct=a["ct"], ks=a["ks"],
                     params_M=a["params"] / 1e6, GFLOP_max=a["flops_max"] / 1e9, GFLOP_mean=a["flops_mean"] / 1e9,
                     infer_ms=a["infer_ms"], train_h=a["train_s"] / 3600, localized=1.0))
for sc in SCEN:
    if MUSIC[sc] is not None:
        rows.append(dict(scenario=sc, model="MUSIC4", **loc_stats(MUSIC[sc]), localized=np.isfinite(MUSIC[sc]).mean()))
TABLE = pd.DataFrame(rows).sort_values(["scenario", "median"])
TABLE.to_csv(OUT / "best_trials.csv", index=False)
display(TABLE.style.format(precision=2, na_rep="").hide(axis="index"))
""")),
    ("md", r"""
Hyperparameters of the best trials. With `*` the value is at the border of the space (first or last of a list of at least 3 numbers, or
in the outer 5% of a range): the optimum could be outside.
"""),
    ("code", when("BEST", "no completed trial yet", r"""
def at_border(v, space):
    if isinstance(space, list):
        return len(space) > 2 and not isinstance(v, str) and v in (min(space), max(space))
    (kind, (lo, hi)), = space.items()
    x = np.log(v / lo) / np.log(hi / lo) if kind == "log" else (v - lo) / (hi - lo)
    return x < 0.05 or x > 0.95


rows = [dict(scenario=k[0], model=f"{k[1]} {k[2]}",
             **{short(p): f"{fmt(v)}{'*' if at_border(v, RULES[k]['space'][p]) else ''}" for p, v in t.params.items()}) for k, t in BEST.items()]
PARAMS = pd.DataFrame(rows).fillna("")
PARAMS.to_csv(OUT / "best_hyperparameters.csv", index=False)
display(PARAMS.style.hide(axis="index"))
""")),
    ("md", r"""
## 4. Error distribution of the best trials
Share of the validation sources with a 3D error below the value on the axis (mean over the draws, per source). MUSIC4 does not reach 1 when it
does not localize some sources.
"""),
    ("code", when("BEST", "no completed trial yet", r"""
fig, axes = plt.subplots(1, len(SCEN), figsize=(5.2 * len(SCEN), 4.4), squeeze=False, sharey=True)
for ax, sc in zip(axes[0], SCEN):
    for k in [k for k in BEST if k[0] == sc]:
        f = DIR / sc / f"{k[1]}_{k[2]}" / f"trial_{BEST[k].number:03d}" / "errors.npz"
        if f.exists():
            e = np.sort(np.load(f)["e3d"].mean(0))
            ax.plot(e, np.arange(1, len(e) + 1) / len(e), color=COL[k[2]], ls=LS[k[1]], lw=1.6, label=f"{k[1]} {k[2]}")
    if MUSIC[sc] is not None:
        e = np.sort(MUSIC[sc][np.isfinite(MUSIC[sc])])
        ax.plot(e, np.arange(1, len(e) + 1) / len(MUSIC[sc]), color="k", ls=":", lw=1.6, label="MUSIC4")
    ax.set(xscale="log", title=sc, xlabel="3D error [m]", ylim=(0, 1)); plain_log(ax.xaxis); ax.grid(True, which="both", alpha=0.3)
axes[0, 0].set_ylabel("share of the sources")
h = {l: a for ax in axes[0] for a, l in zip(*ax.get_legend_handles_labels())}
fig.legend(h.values(), h.keys(), loc="upper center", ncol=5, fontsize=8, bbox_to_anchor=(0.5, 0.0), frameon=False)
plt.tight_layout(); save(fig, "cdf.png"); plt.show()
""")),
    ("md", r"""
## 5. Which hyperparameters matter
Share of the variation of the error explained by each hyperparameter (fANOVA on the completed trials, the sum of a column is 1). Only the
studies with at least MIN_TRIALS completed trials; with so few trials it is an indication, not a measure.
"""),
    ("code", r"""
MIN_TRIALS = 15
IMP = {}
for k in STUDY:
    if len(DONE[k]) >= MIN_TRIALS:
        IMP[k] = {short(p): v for p, v in optuna.importance.get_param_importances(
            STUDY[k], evaluator=optuna.importance.FanovaImportanceEvaluator(seed=0)).items()}
if IMP:
    I = pd.DataFrame(IMP)
    I = I.loc[I.mean(axis=1).sort_values(ascending=False).index]
    I.to_csv(OUT / "importance.csv")
    fig, ax = plt.subplots(figsize=(1.6 + 0.62 * I.shape[1], 0.6 + 0.36 * len(I)))
    im = ax.imshow(I.values.astype(float), cmap="Blues", vmin=0, vmax=max(0.5, np.nanmax(I.values)), aspect="auto")
    for (i, j), v in np.ndenumerate(I.values.astype(float)):
        if np.isfinite(v):
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7, color="white" if v > 0.35 else "0.2")
    ax.set_xticks(range(I.shape[1]), [f"{k[0]} {k[1]} {k[2]}" for k in I.columns], rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(I)), I.index, fontsize=9)
    fig.colorbar(im, ax=ax, label="importance", shrink=0.8)
    save(fig, "importance.png"); plt.show()
else:
    print(f"no study with {MIN_TRIALS} completed trials yet")
"""),
    ("md", r"""
Error against each hyperparameter in the best study of every scenario: every dot is a completed trial (the darker, the later), the star is the best.
"""),
    ("code", when("BEST", "no completed trial yet", r"""
for sc in SCEN:
    ks = [k for k in BEST if k[0] == sc]
    if not ks:
        continue
    k = min(ks, key=lambda k: BEST[k].value)
    space, ts = RULES[k]["space"], DONE[k]
    n = int(np.ceil(len(space) / 5))
    fig, axes = plt.subplots(n, 5, figsize=(15, 2.9 * n), squeeze=False, sharey=True)
    for ax in axes.flat[len(space):]:
        ax.set_axis_off()
    for ax, (p, s) in zip(axes.flat, space.items()):
        listed = isinstance(s, list)
        x = [s.index(t.params[p]) if listed else t.params[p] for t in ts + [BEST[k]]]
        jit = np.random.default_rng(0).uniform(-0.15, 0.15, len(ts)) if listed else 0
        ax.scatter(np.array(x[:-1]) + jit, [t.value for t in ts], c=[t.number for t in ts], cmap="Blues", vmin=-20, s=22,
                   edgecolors="0.4", linewidths=0.3)
        ax.plot(x[-1], BEST[k].value, "*", color="#d55e00", ms=13, mec="k", mew=0.5)
        if listed:
            ax.set_xticks(range(len(s)), s); ax.set_xlim(-0.5, len(s) - 0.5)
        elif "log" in s:
            ax.set_xscale("log")
        ax.set_yscale("log"); plain_log(ax.yaxis); ax.set_xlabel(short(p)); ax.grid(True, alpha=0.3)
    for a in axes[:, 0]:
        a.set_ylabel("median 3D error [m]")
    fig.suptitle(f"{sc}, {k[1]} {k[2]}: {len(ts)} completed trials", x=0.01, ha="left")
    plt.tight_layout(); save(fig, f"slices_{sc}.png"); plt.show()
""")),
]

nb = {"cells": [dict(cell_type="markdown" if k == "md" else "code", metadata={}, source=t.strip("\n"),
                     **({} if k == "md" else dict(outputs=[], execution_count=None))) for k, t in CELLS],
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
Path(__file__).resolve().parents[1].joinpath("05_tuning.ipynb").write_text(json.dumps(nb, indent=1))
print(f"05_tuning written, {len(CELLS)} cells")
