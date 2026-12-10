"""
Builds notebooks/06_validation.ipynb (run from the repo root: python notebooks/make/make_06_validation.py).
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
# 06 Validation
The best trial of every study of the tuning (`05_tuning`), checked before the test sources are used. The best of many trials on the same
validation sources can be there by luck, so here every model is measured again.

1. **Calibration network**: the small network from the chart to x, y, z, chosen for every model with the known sources only
   (`src/charting/common/calib_tuning.py`).
2. **Cross validation**: every model trained again 8 times, each time without one eighth of the train and val sources
   (`src/charting/common/crossval.py`). Every source has an error from a network that never saw it.
3. **Which models are really better**: paired bootstrap on the errors of the cross validation, source by source.
4. **Against MUSIC4**, on the sources that it localizes.
5. **One architecture for all the scenes** (`src/charting/common/choice.py`).
6. **Against the supervised reference** (`src/charting/common/supervised.py`): the chosen architecture taught with the true positions.

Everything is read from `results/optuna/` at every *Run All*; what is not there yet is skipped. Figures and tables are saved in
`results/report/validation/`. The test sources are never used here.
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

from src.charting.common import choice, supervised
from src.charting.common.calib_tuning import best_folders
from src.metrics.metrics import STATS, loc_stats, paired_bootstrap

OUT = ROOT / "results" / "report" / "validation"
OUT.mkdir(parents=True, exist_ok=True)
COL = dict(mlp="#0072b2", gru="#d55e00", lstm="#009e73", tf="#cc79a7")      # colour: head
LS = dict(csi="--", feat="-")                                               # line: pipeline
pd.set_option("display.width", 250, "display.max_columns", 50)

BEST = {}                                                                   # (scenario, pipeline, head): folder of the best trial
for f in best_folders(root=ROOT / "results" / "optuna"):
    BEST[(f.parent.parent.name, *f.parent.name.split("_"))] = f
read = lambda name: {k: json.loads((f / name).read_text()) for k, f in BEST.items() if (f / name).exists()}
TUNED, NET, CV = read("metrics.json"), read("calibration.json"), read("cv/cv.json")
ERR = {}                                                                    # error of every source left out, mean over the draws
for k in CV:
    z = np.load(BEST[k] / "cv" / "cv.npz")
    ERR[k] = pd.Series(z["e3d"].mean(0), index=z["ids"])
SCEN = sorted({k[0] for k in BEST})


def save(fig, name):
    fig.savefig(OUT / name, dpi=150, facecolor="white", bbox_inches="tight")


def plain_log(a):
    a.set_major_locator(LogLocator(subs=(1, 2, 5)))
    a.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    a.set_minor_formatter(NullFormatter())


def model(k):
    return f"{k[1]} {k[2]}"


def verdict(d, ci):
    return "no significant difference" if ci[0] <= 0 <= ci[1] else "better" if d < 0 else "worse"


def legend_below(fig, axes):
    h = {l: a for ax in axes.flat for a, l in zip(*ax.get_legend_handles_labels())}
    fig.legend(h.values(), h.keys(), loc="upper center", ncol=5, fontsize=8, bbox_to_anchor=(0.5, 0.0), frameon=False)


print(f"best trials {len(BEST)}, calibration network chosen {len(NET)}, cross validation complete {len(CV)}" if BEST
      else "no study of the tuning with completed trials yet")
for k in BEST:
    if k not in CV and (n := len(list((BEST[k] / "cv").glob("fold_*.npz")))):
        print(f"  {k[0]} {model(k)}: cross validation running, {n} folds done")
"""),
    ("md", r"""
## 1. Calibration network
`cv`: median error on the known sources left out, with the network of the tuning (`usual`) and with the chosen one. `val`: the same comparison
on the validation sources, which were not used for the choice; `difference` is chosen minus usual, with its 95% interval.
`*`: more neurons than this were not tried.
"""),
    ("code", when("NET", "no calibration network chosen yet (calib_tuning --best)", r"""
rows = []
for k, r in NET.items():
    n, widest = r["net"], max(t["width"] for t in r["table"])
    rows.append(dict(scenario=k[0], model=model(k), known=r["n_known"], neurons=f"{n['width']}{'*' if n['width'] == widest else ''}", lr=f"{n['lr']:g}",
                     wd=f"{n['wd']:g}", iters=n["iters"], cv_usual=r["cv_usual"], cv=r["cv"], val_usual=r["val_usual"]["median"],
                     val=r["val"]["median"], difference=r["diff"], low=r["ci"][0], high=r["ci"][1], chosen_is=verdict(r["diff"], r["ci"])))
T1 = pd.DataFrame(rows)
T1.to_csv(OUT / "calibration.csv", index=False)
display(T1.style.format(precision=2, na_rep="").hide(axis="index"))
""")),
    ("code", when("NET", "no calibration network chosen yet", r"""
scs = [sc for sc in SCEN if any(k[0] == sc for k in NET)]
fig, axes = plt.subplots(1, len(scs), figsize=(5.2 * len(scs), 4.2), squeeze=False)
for ax, sc in zip(axes[0], scs):
    for k in [k for k in NET if k[0] == sc]:
        t = pd.DataFrame(NET[k]["table"]).groupby("width")["cv"].min()
        ax.plot(t.index, t.values, marker="o", ms=4, color=COL[k[2]], ls=LS[k[1]], label=model(k))
    ax.set(xscale="log", yscale="log", title=sc, xlabel="neurons of the calibration network"); ax.set_xticks(t.index, t.index)
    ax.xaxis.set_minor_formatter(NullFormatter()); plain_log(ax.yaxis); ax.grid(True, which="both", alpha=0.3)
axes[0, 0].set_ylabel("median 3D error, known sources left out [m]")
legend_below(fig, axes); plt.tight_layout(); save(fig, "calibration_neurons.png"); plt.show()
""")),
    ("md", r"""
## 2. Cross validation
Errors on all the train and val sources, each from the network that did not see it (mean over the draws of the known sources). `per fold`: median
error of the 8 folds, mean and standard deviation. `tuning`: median of the same trial on the val sources in the tuning; if the cross validation is clearly
worse, the trial was partly lucky (the calibration network is also different).
"""),
    ("code", when("CV", "no complete cross validation yet (crossval --best)", r"""
T2 = pd.DataFrame([dict(scenario=k[0], model=model(k), sources=m["n"], **{s: m[s] for s in STATS}, per_fold=m["fold_mean"], per_fold_std=m["fold_std"],
                        tuning=TUNED[k]["median"], params_M=TUNED[k]["params"] / 1e6, GFLOP_max=TUNED[k]["flops_max"] / 1e9) for k, m in CV.items()])
T2 = T2.sort_values(["scenario", "median"])
T2.to_csv(OUT / "cross_validation.csv", index=False)
display(T2.style.format(precision=2).hide(axis="index"))
""")),
    ("code", when("CV", "no complete cross validation yet", r"""
scs = [sc for sc in SCEN if any(k[0] == sc for k in CV)]
fig, axes = plt.subplots(1, len(scs), figsize=(5.2 * len(scs), 4.2), squeeze=False)
for ax, sc in zip(axes[0], scs):
    ks = sorted([k for k in CV if k[0] == sc], key=lambda k: CV[k]["fold_mean"])
    for i, k in enumerate(ks):
        v = CV[k]["fold_median"]
        ax.scatter(np.full(len(v), i) + np.linspace(-0.15, 0.15, len(v)), v, s=22, color=COL[k[2]], alpha=0.7)
        ax.plot([i - 0.3, i + 0.3], [np.mean(v)] * 2, color="k", lw=1.5)
    ax.set_xticks(range(len(ks)), [model(k) for k in ks], rotation=40, ha="right")
    ax.set(title=sc, yscale="log"); plain_log(ax.yaxis); ax.grid(True, which="both", axis="y", alpha=0.3)
axes[0, 0].set_ylabel("median 3D error of a fold [m]")
fig.suptitle("Every dot is a fold, the line is their mean", x=0.01, ha="left", fontsize=10)
plt.tight_layout(); save(fig, "folds.png"); plt.show()
""")),
    ("code", when("CV", "no complete cross validation yet", r"""
fig, axes = plt.subplots(1, len(scs), figsize=(5.2 * len(scs), 4.4), squeeze=False, sharey=True)
for ax, sc in zip(axes[0], scs):
    for k in [k for k in CV if k[0] == sc]:
        e = np.sort(ERR[k].values)
        ax.plot(e, np.arange(1, len(e) + 1) / len(e), color=COL[k[2]], ls=LS[k[1]], lw=1.6, label=model(k))
    ax.set(xscale="log", title=sc, xlabel="3D error [m]", ylim=(0, 1)); plain_log(ax.xaxis); ax.grid(True, which="both", alpha=0.3)
axes[0, 0].set_ylabel("share of the sources")
legend_below(fig, axes); plt.tight_layout(); save(fig, "cdf.png"); plt.show()
""")),
    ("md", r"""
## 3. Which models are really better
In every scenario each model against the one with the lowest median in the cross validation, on the same sources. The sources are drawn again 2000
times: if the interval of the difference contains zero, the two models are equivalent. With several comparisons in a scenario some would look
different by chance, so the intervals are wider than 95% (Bonferroni: the 5% is divided by the number of comparisons). The bootstrap covers the choice
of the sources, not a new training from another seed.
"""),
    ("code", when("CV", "no complete cross validation yet", r"""
rows = []
for sc in scs:
    ks = sorted([k for k in CV if k[0] == sc], key=lambda k: ERR[k].median())
    for k in ks[1:]:
        ids = ERR[k].index.intersection(ERR[ks[0]].index)
        d, ci = paired_bootstrap(ERR[k][ids].values, ERR[ks[0]][ids].values, alpha=0.05 / (len(ks) - 1))
        rows.append(dict(scenario=sc, best=model(ks[0]), model=model(k), sources=len(ids), median_best=ERR[ks[0]][ids].median(), median=ERR[k][ids].median(),
                         difference=d, low=ci[0], high=ci[1], compared_with_best=verdict(d, ci)))
T3 = pd.DataFrame(rows)
T3.to_csv(OUT / "bootstrap.csv", index=False)
if len(T3):
    display(T3.style.format(precision=3).hide(axis="index"))
else:
    print("only one model per scenario so far, nothing to compare")
""")),
    ("code", when("CV and len(T3)", "nothing to compare yet", r"""
sb = list(dict.fromkeys(T3["scenario"]))
fig, axes = plt.subplots(1, len(sb), figsize=(5.2 * len(sb), 3.8), squeeze=False)
for ax, sc in zip(axes[0], sb):
    t = T3[T3["scenario"] == sc].iloc[::-1].reset_index(drop=True)
    for i, r in t.iterrows():
        same = r["low"] <= 0 <= r["high"]
        ax.plot([r["low"], r["high"]], [i, i], color="0.6" if same else COL[r["model"].split()[1]], lw=3)
        ax.plot(r["difference"], i, "o", color="0.6" if same else COL[r["model"].split()[1]], mec="k", mew=0.5)
    ax.axvline(0, color="k", lw=1)
    ax.set_yticks(range(len(t)), t["model"]); ax.grid(True, axis="x", alpha=0.3)
    ax.set(title=f"{sc}, best: {t['best'][0]}", xlabel="median error minus that of the best [m]")
fig.suptitle("Grey: no significant difference from the best", x=0.01, ha="left", fontsize=10)
plt.tight_layout(); save(fig, "bootstrap.png"); plt.show()
""")),
    ("md", r"""
## 4. Against MUSIC4
The errors of the cross validation on the val sources, against MUSIC4 with the same waypoints. MUSIC4 does not localize every source (share in
`music_localized`): the difference is only on those that it localizes, which is in its favour.
"""),
    ("code", when("CV", "no complete cross validation yet", r"""
rows = []
for sc in scs:
    ks = sorted([k for k in CV if k[0] == sc], key=lambda k: ERR[k].median())
    wp = json.loads((BEST[ks[0]] / "config.json").read_text()).get("waypoints", "all")
    f = ROOT / "results" / "music" / f"{sc}_val{'' if wp == 'all' else '_' + wp}.npz"
    if not f.exists():
        print(f"{sc}: {f.relative_to(ROOT)} not there yet, skipped")
        continue
    z = np.load(f)
    mu = pd.Series(np.linalg.norm(z["est"] - z["true"], axis=1), index=z["ids"])
    for k in ks:
        ids = ERR[k].index.intersection(mu.index[mu.notna()])
        d, ci = paired_bootstrap(ERR[k][ids].values, mu[ids].values, alpha=0.05 / len(ks))
        rows.append(dict(scenario=sc, model=model(k), sources=len(ids), median=ERR[k][ids].median(), p90=loc_stats(ERR[k][ids])["p90"],
                         music_median=mu[ids].median(), music_p90=loc_stats(mu[ids])["p90"], music_localized=mu.notna().mean(),
                         difference=d, low=ci[0], high=ci[1], compared_with_music=verdict(d, ci)))
T4 = pd.DataFrame(rows)
if len(T4):
    T4.to_csv(OUT / "music.csv", index=False)
    display(T4.style.format(precision=2).hide(axis="index"))
""")),
    ("md", r"""
## 5. One architecture for all the scenes
All the metrics count, the tails too. In every scene each metric is divided by the lowest one of that scene; `score` is the mean of these ratios over the 5 metrics
and the scenes: 1.00 is the best everywhere, 1.10 is on average 10% worse than the best. The other columns are the mean ratio of one metric over the scenes and of one
scene over the metrics; `first`: how many times the model is the best. The lowest score is only a proposal: `python -m src.charting.common.choice --approve <model>`
makes the choice, after looking also at section 3 (models that are not significantly different).
"""),
    ("code", when("CV", "no complete cross validation yet", r"""
cv = {sc.removesuffix("_lawn"): {f"{k[1]}_{k[2]}": {s: CV[k][s] for s in STATS} for k in CV if k[0] == sc} for sc in scs}
score = choice.scores(cv)
missing = [s for s in choice.SCENES if s not in cv]
if missing:
    print(f"without {', '.join(missing)}: not there yet, the order can still change")
if score:
    T5 = pd.DataFrame([dict(model=m.replace("_", " "), **x) for m, x in score.items()])
    T5.to_csv(OUT / "choice.csv", index=False)
    display(T5.style.format(precision=3).hide(axis="index"))
    fig, ax = plt.subplots(figsize=(11, 0.45 * len(T5) + 1.6))
    cols = [f"{s}\n{k}" for s in cv for k in STATS]
    R = np.array([[cv[s][m][k] / min(cv[s][n][k] for n in score) for s in cv for k in STATS] for m in score])
    im = ax.imshow(R, cmap="viridis_r", vmin=1, vmax=max(1.05, np.percentile(R, 90)), aspect="auto")
    for (a, b), v in np.ndenumerate(R):
        ax.text(b, a, f"{v:.2f}", ha="center", va="center", fontsize=8, color="white" if v > (1 + im.get_clim()[1]) / 2 else "black")
    ax.set_xticks(range(len(cols)), cols, fontsize=8); ax.set_yticks(range(len(T5)), T5["model"])
    ax.set_title("Error divided by the lowest of the scene (1.00: the best), best score on top", loc="left", fontsize=10)
    plt.tight_layout(); save(fig, "choice.png"); plt.show()
    print(f"proposal: {T5['model'][0]}")
else:
    print("no model has a cross validation in every scene yet")
print(f"chosen: {choice.load()['model'].replace('_', ' ')}" if choice.FILE.exists() else "not approved yet (python -m src.charting.common.choice --approve <model>)")
""")),
    ("md", r"""
## 6. Against the supervised reference
The chosen architecture taught in two ways, each with its own tuning: with the triplets, which tell only who is closer, plus the calibration network on 5% of known
sources (`triplets`), and with the true position of every train source (`supervised`). The same sources and folds; `difference` is triplets minus supervised, so
a positive one is what is paid for not having all the positions.
"""),
    ("code", r"""
rows, SUP = [], {}
name = choice.load()["model"] if choice.FILE.exists() else None
for f in best_folders(model=name, root=supervised.OUT) if name else []:
    k = (f.parent.parent.name, *name.split("_"))
    if k in ERR and (f / "cv" / "cv.npz").exists():
        z = np.load(f / "cv" / "cv.npz")
        SUP[k] = pd.Series(z["e3d"].mean(0), index=z["ids"])
for k, s in SUP.items():
    ids = ERR[k].index.intersection(s.index)
    d, ci = paired_bootstrap(ERR[k][ids].values, s[ids].values)
    rows.append(dict(scenario=k[0], model=model(k), sources=len(ids), **{f"triplets_{x}": v for x, v in loc_stats(ERR[k][ids].values).items() if x in STATS},
                     **{f"supervised_{x}": v for x, v in loc_stats(s[ids].values).items() if x in STATS},
                     difference=d, low=ci[0], high=ci[1], triplets_are=verdict(d, ci)))
if rows:
    T6 = pd.DataFrame(rows)
    T6.to_csv(OUT / "supervised.csv", index=False)
    display(T6.style.format(precision=2).hide(axis="index"))
    fig, axes = plt.subplots(1, len(SUP), figsize=(5.2 * len(SUP), 4.4), squeeze=False, sharey=True)
    for ax, (k, s) in zip(axes[0], SUP.items()):
        for e, c, l in ((ERR[k], COL[k[2]], "triplets, 5% known"), (s, "k", "supervised, all known")):
            e = np.sort(e.values)
            ax.plot(e, np.arange(1, len(e) + 1) / len(e), color=c, lw=1.8, label=l)
        ax.set(xscale="log", title=f"{k[0]}, {model(k)}", xlabel="3D error [m]", ylim=(0, 1)); plain_log(ax.xaxis); ax.grid(True, which="both", alpha=0.3)
    axes[0, 0].set_ylabel("share of the sources")
    legend_below(fig, axes); plt.tight_layout(); save(fig, "supervised_cdf.png"); plt.show()
else:
    print("no supervised reference with a complete cross validation yet" if name else "the architecture is not chosen yet")
"""),
]

nb = {"cells": [dict(cell_type="markdown" if k == "md" else "code", metadata={}, source=t.strip("\n"),
                     **({} if k == "md" else dict(outputs=[], execution_count=None))) for k, t in CELLS],
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
Path(__file__).resolve().parents[1].joinpath("06_validation.ipynb").write_text(json.dumps(nb, indent=1))
print(f"06_validation written, {len(CELLS)} cells")
