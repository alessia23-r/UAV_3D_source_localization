"""
Builds notebooks/07_complexity.ipynb (run from the repo root: python notebooks/make/make_07_complexity.py).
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
# 07 Complexity
How much network is needed. The complexity of a model is measured in three ways (`src/charting/common/complexity.py`):
- **parameters**: how large the network is;
- **FLOP**: operations to place one source in the chart; `max` when every waypoint is usable, `mean` with the mean number of usable waypoints of
  the scenario (the encoder works only on those);
- **inference time**: for one source alone, on the GPU of the run.

1. **The same network in 4 sizes** (`src/charting/common/scaling.py`): the best trial of every study with its widths multiplied by 1/4, 1/2, 1 and 2 and
   everything else unchanged, so only the size changes. The hyperparameters were chosen for size 1, which is therefore a little favoured. Size 1 is
   the trial itself, its chart placed with the chosen calibration network (`size_1/`).
2. **How small a network can be** without losing accuracy (paired bootstrap against size 1).
3. **All the completed trials of the tuning**: here the other hyperparameters change too, so it shows what was found, not the effect of the size.
4. **Where the time goes**: the PyTorch profiler on the best trial of every study (`complexity.profile`, written by `slurm/complexity.sh`).

Errors on the validation sources. In sections 1 and 2 the small calibration network (chart to x, y, z) is the one chosen for every model
(`calib_tuning.py`, `validation.sh`), as in the cross validation and on the trajectories; it is counted apart (`params_calib_k`, `MFLOP_calib`) and
together with the large network (`params_total_M`, `GFLOP_max_total`); the figures use the large network alone. Section 3 shows the trials as the
tuning measured them, with its usual calibration network and the large network alone. The profiler (section 4) times the large network. Everything is read from `results/optuna/` at every
*Run All*, what is not there yet is skipped. Figures and tables are saved in `results/report/complexity/`.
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
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
from IPython.display import display

from src.charting.common.calib_tuning import best_folders
from src.charting.common.scaling import FACTORS
from src.metrics.metrics import STATS, paired_bootstrap

DIR = ROOT / "results" / "optuna"
OUT = ROOT / "results" / "report" / "complexity"
OUT.mkdir(parents=True, exist_ok=True)
COL = dict(mlp="#0072b2", gru="#d55e00", lstm="#009e73", tf="#cc79a7")      # colour: head
LS, MK = dict(csi="--", feat="-"), dict(csi="o", feat="s")                  # line and marker: pipeline
pd.set_option("display.width", 250, "display.max_columns", 50)


def row(f, **first):
    m = json.loads((f / "metrics.json").read_text())
    g = lambda k, s=1: m[k] / s if k in m else np.nan                 # noqa: E731, not in the trials of the tuning
    return dict(first, **{s: m[s] for s in STATS}, params_M=m["params"] / 1e6, params_calib_k=g("params_calib", 1e3), params_total_M=g("params_total", 1e6),
                GFLOP_max=m["flops_max"] / 1e9, GFLOP_mean=m["flops_mean"] / 1e9, MFLOP_calib=g("flops_calib", 1e6), GFLOP_max_total=g("flops_max_total", 1e9),
                infer_ms=m["infer_ms"], train_h=m["train_s"] / 3600, memory_GB=m["mem_gb"], folder=f)


rows = []
for f in best_folders(root=DIR):
    p, h = f.parent.name.split("_")
    for x in sorted((1, *FACTORS)):
        d = f / f"size_{x:g}"                                       # size 1: the trial with the chosen calibration network
        if (d / "metrics.json").exists():
            rows.append(row(d, scenario=f.parent.parent.name, pipeline=p, head=h, size=x))
SIZES = pd.DataFrame(rows)
TRIALS = pd.DataFrame([row(f.parent, scenario=f.parents[2].name, pipeline=f.parents[1].name.split("_")[0], head=f.parents[1].name.split("_")[1])
                       for f in sorted(DIR.glob("*/*/trial_*/metrics.json"))])
SCEN = sorted(set(TRIALS["scenario"])) if len(TRIALS) else []
HAS = len(SIZES) > 0 and (SIZES["size"] != 1).any()
PROF = [f for f in best_folders(root=DIR) if (f / "profile" / "summary.json").exists()]


def save(fig, name):
    fig.savefig(OUT / name, dpi=150, facecolor="white", bbox_inches="tight")


def plain_log(a):
    a.set_major_locator(LogLocator(subs=(1, 2, 5)))
    a.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    a.set_minor_formatter(NullFormatter())


def legend_below(fig, axes):
    h = {l: a for ax in axes.flat for a, l in zip(*ax.get_legend_handles_labels())}
    fig.legend(h.values(), h.keys(), loc="upper center", ncol=4, fontsize=8, bbox_to_anchor=(0.5, 0.0), frameon=False)


print(f"completed trials {len(TRIALS)}, best trials {(SIZES['size'] == 1).sum()}, networks in another size {(SIZES['size'] != 1).sum()}" if len(SIZES)
      else "no completed trial of the tuning yet")
"""),
    ("md", r"""
## 1. The same network in 4 sizes
"""),
    ("code", when("HAS", "no network in another size yet (scaling --best)", r"""
T1 = SIZES.drop(columns="folder")
T1.to_csv(OUT / "sizes.csv", index=False)
display(T1.style.format(precision=2, na_rep="").hide(axis="index"))
""")),
    ("code", when("HAS", "no network in another size yet", r"""
X = [("params_M", "parameters [million]"), ("GFLOP_max", "operations per source, every waypoint usable [GFLOP]")]
scs = sorted(set(SIZES.loc[SIZES["size"] != 1, "scenario"]))
fig, axes = plt.subplots(len(X), len(scs), figsize=(5.2 * len(scs), 4.1 * len(X)), squeeze=False, sharey="col")
for i, (c, label) in enumerate(X):
    for ax, sc in zip(axes[i], scs):
        for (p, h), t in SIZES[SIZES["scenario"] == sc].groupby(["pipeline", "head"]):
            t = t.sort_values("size")
            ax.plot(t[c], t["median"], color=COL[h], ls=LS[p], marker=MK[p], ms=5, label=f"{p} {h}")
            b = t[t["size"] == 1]
            ax.plot(b[c], b["median"], marker=MK[p], ms=10, mfc="none", mec=COL[h], ls="none")
        ax.set(xscale="log", yscale="log", title=sc if i == 0 else "", xlabel=label)
        plain_log(ax.xaxis); plain_log(ax.yaxis); ax.grid(True, which="both", alpha=0.3); ax.tick_params(axis="x", labelsize=8)
    axes[i, 0].set_ylabel("median 3D error [m]")
fig.suptitle("Widths x 1/4, 1/2, 1 (large marker) and 2", x=0.01, ha="left", fontsize=10)
legend_below(fig, axes); plt.tight_layout(); save(fig, "sizes.png"); plt.show()
""")),
    ("md", r"""
## 2. How small a network can be
Every size against size 1 of the same model, on the same validation sources (errors averaged over the draws of the known sources). If the interval of the
difference contains zero the two sizes are equivalent; with 3 comparisons per model the 5% is divided by 3. `smallest_equivalent` in the second table is
the smallest size that is not worse than size 1, with what it saves.
"""),
    ("code", when("HAS", "no network in another size yet", r"""
def errors(f):
    z = np.load(f / "errors.npz")
    return pd.Series(z["e3d"].mean(0), index=z["ids"])


rows, small = [], []
for (sc, p, h), t in SIZES.groupby(["scenario", "pipeline", "head"]):
    one = t[t["size"] == 1].iloc[0]
    e1, equal = errors(one["folder"]), [one]
    for _, r in t[t["size"] != 1].iterrows():
        e = errors(r["folder"])
        ids = e.index.intersection(e1.index)
        d, ci = paired_bootstrap(e[ids].values, e1[ids].values, alpha=0.05 / len(FACTORS))
        v = "no significant difference" if ci[0] <= 0 <= ci[1] else "better" if d < 0 else "worse"
        rows.append(dict(scenario=sc, model=f"{p} {h}", size=r["size"], median=e[ids].median(), median_size_1=e1[ids].median(), difference=d, low=ci[0],
                         high=ci[1], compared_with_size_1=v))
        equal += [r] if v != "worse" else []
    if len(t) > 1:
        s = min(equal, key=lambda r: r["size"])
        small.append(dict(scenario=sc, model=f"{p} {h}", smallest_equivalent=s["size"], median=s["median"], params_M=s["params_M"], params_total_M=s["params_total_M"], GFLOP_max=s["GFLOP_max"],
                          parameters_vs_size_1=s["params_M"] / one["params_M"], GFLOP_vs_size_1=s["GFLOP_max"] / one["GFLOP_max"]))
T2, T3 = pd.DataFrame(rows), pd.DataFrame(small)
T2.to_csv(OUT / "sizes_bootstrap.csv", index=False); T3.to_csv(OUT / "smallest_equivalent.csv", index=False)
display(T2.style.format(precision=3).format("{:g}", subset=["size"]).hide(axis="index"))
display(T3.style.format(precision=2).format("{:g}", subset=["smallest_equivalent"]).hide(axis="index"))
""")),
    ("md", r"""
## 3. All the completed trials
Every dot is a trial of the tuning. The black line joins the trials that no other one beats in both error and complexity (Pareto front): it gives the
lowest error found for a given complexity.
"""),
    ("code", when("len(TRIALS)", "no completed trial of the tuning yet", r"""
def front(t, c):
    t = t.sort_values([c, "median"])
    return t[t["median"] < np.r_[np.inf, np.minimum.accumulate(t["median"].values)[:-1]]]


X = [("params_M", "parameters [million]"), ("GFLOP_max", "operations per source, every waypoint usable [GFLOP]")]
fig, axes = plt.subplots(len(X), len(SCEN), figsize=(5.2 * len(SCEN), 4.1 * len(X)), squeeze=False, sharey="col")
for i, (c, label) in enumerate(X):
    for ax, sc in zip(axes[i], SCEN):
        s = TRIALS[TRIALS["scenario"] == sc]
        for (p, h), t in s.groupby(["pipeline", "head"]):
            ax.scatter(t[c], t["median"], s=20, marker=MK[p], color=COL[h] if p == "feat" else "none", edgecolors=COL[h], alpha=0.7, label=f"{p} {h}")
        f = front(s, c)
        ax.plot(f[c], f["median"], color="k", lw=1.2, label="Pareto front")
        ax.set(xscale="log", yscale="log", title=sc if i == 0 else "", xlabel=label)
        plain_log(ax.xaxis); plain_log(ax.yaxis); ax.grid(True, which="both", alpha=0.3); ax.tick_params(axis="x", labelsize=8)
    axes[i, 0].set_ylabel("median 3D error [m]")
legend_below(fig, axes); plt.tight_layout(); save(fig, "trials.png"); plt.show()
""")),
    ("code", when("len(TRIALS)", "no completed trial of the tuning yet", r"""
T4 = pd.concat([front(TRIALS[TRIALS["scenario"] == sc], "GFLOP_max") for sc in SCEN]).drop(columns="folder")
T4.to_csv(OUT / "pareto_gflop.csv", index=False)
print("trials on the Pareto front of error and operations")
display(T4.style.format(precision=2, na_rep="").hide(axis="index"))
""")),
    ("md", r"""
## 4. Where the time goes
The PyTorch profiler on the best trial of every study, with its own hyperparameters: 4 training steps recorded after 4 of warm up, then the placement of
one source with every waypoint usable (20 times). Times per step:
- `step`: wall time of a step; `GPU busy`: time in which at least one GPU kernel or copy runs, and its share of the step (below 1: the GPU waits for the
  CPU, for example to launch the operations);
- `forward` of every part of the network (`rows`: the encoder of the waypoints, `head`, `fusion` in feat), timed on the GPU; in training the rest of the
  step is the backward pass and the optimiser, not split by part;
- `memory`: peak of the GPU memory.

The traces are in `<trial>/profile/tb/`: `tensorboard --logdir <that folder>`, or drag a `.pt.trace.json` file on ui.perfetto.dev. The 30 heaviest
operations are in `train.txt` and `infer.txt` of the same folder.
"""),
    ("code", when("PROF", "no profile yet (sbatch slurm/complexity.sh <scenario> ..., after the choice)", r"""
rows = []
for f in PROF:
    s = json.loads((f / "profile" / "summary.json").read_text())
    for phase in ("train", "infer"):
        x = s[phase]
        rows.append(dict(scenario=f.parent.parent.name, model=f.parent.name.replace("_", " "), phase=phase, step_ms=x["step_ms"],
                         gpu_busy_ms=x["gpu_busy_ms"], gpu_busy=x["gpu_busy"], **{f"forward_{k}_ms": v for k, v in x["parts_ms"].items()},
                         memory_GB=x["mem_gb"]))
T5 = pd.DataFrame(rows)
T5.to_csv(OUT / "profile.csv", index=False)
display(T5.style.format(precision=2, na_rep="").format("{:.0%}", subset=["gpu_busy"]).hide(axis="index"))
""")),
]

nb = {"cells": [dict(cell_type="markdown" if k == "md" else "code", metadata={}, source=t.strip("\n"),
                     **({} if k == "md" else dict(outputs=[], execution_count=None))) for k, t in CELLS],
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
Path(__file__).resolve().parents[1].joinpath("07_complexity.ipynb").write_text(json.dumps(nb, indent=1))
print(f"07_complexity written, {len(CELLS)} cells")
