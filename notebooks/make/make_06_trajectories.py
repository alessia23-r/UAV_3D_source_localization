"""
Builds notebooks/06_trajectories.ipynb (run from the repo root: python notebooks/make/make_06_trajectories.py).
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
# 06 Trajectories
Every model of the tuning on every flight, **on the val sources**, before the choice of the model
(`final.py --all-models --val`). The best trial of each of the 8 studies of a scene (csi and feat, heads mlp, gru,
lstm, tf) is trained again from zero on each flight with the hyperparameters found on the serpentine (no new tuning)
and the calibration network chosen in `05_validation`. The flights are those of MUSIC4 (`03_music`): the serpentine
`lawn20x20`, `lawn40x40` and the named subsets, at 20 m and at 100 m, plus the **ablation on the number of waypoints**
at 20 m (`thin<k>`: the serpentine halved again and again on its 20 m grid, the waypoints spread evenly, down to the 4
`corners`; in plain and rural `thin2` is `lawn40x40`).

The question is whether the best model depends on the flight: a short or sparse flight may want another model than the
whole serpentine. The choice is made on these results and on the cross validation of `05_validation`; the test sources
are used only afterwards (`08_results`).

1. **Table** per scene, height, flight and model, with MUSIC4 on the same waypoints and val sources.
2. **Every flight**: the median of every model and of MUSIC4, one figure per scene and height.
3. **Ablation**: the median against the number of waypoints, one curve per model and MUSIC4.
4. **The best model of every flight**: which models are equivalent to it and how it compares with MUSIC4.
5. **Summary**: every model against the best one of each flight, as a map.

Errors: 3D on the val sources, mean over the 3 draws of the known sources (5%). The hyperparameters were tuned on the
serpentine, so on the other flights they may not be the best ones for any model. MUSIC4 does not localize every source:
its errors are on the localized ones and their share is in `localized`; a comparison with it is a paired bootstrap on
the sources it localizes, so in its favour. What is not there yet is skipped. Figures and tables in
`results/report/trajectories/`.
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

from src.charting.common.final import VAL
from src.charting.common.report import errors, music
from src.metrics.metrics import STATS, loc_stats, paired_bootstrap

OUT = ROOT / "results" / "report" / "trajectories"
OUT.mkdir(parents=True, exist_ok=True)
COL = dict(mlp="#0072b2", gru="#d55e00", lstm="#009e73", tf="#cc79a7")      # colour: head
LS, MK = dict(csi="--", feat="-"), dict(csi="o", feat="s")                  # line and marker: pipeline
HEIGHT = dict(lawn="20 m", lawn100="100 m")
ORDER = ["lawn20x20", "lawn40x40", "half", "street", "lshape", "cross", "around6", "perimeter", "square", "corners"]
pd.set_option("display.width", 250, "display.max_columns", 50)


def plain_log(a):
    a.set_major_locator(LogLocator(subs=(1, 2, 5)))
    a.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    a.set_minor_formatter(NullFormatter())


def save(fig, name):
    fig.savefig(OUT / name, dpi=150, facecolor="white", bbox_inches="tight")


rows = []
for f in sorted(VAL.glob("*/*/*/metrics.json")):
    d = f.parent
    sc, wp, m = d.parts[-3:]
    if m.startswith("supervised_"):
        continue
    met = json.loads(f.read_text())
    p, h = m.split("_")
    rows.append(dict(scene=sc.split("_")[0], scenario=sc, height=HEIGHT[sc.split("_")[1]], flight=wp, model=f"{p} {h}", pipeline=p,
                     head=h, W=int(met.get("W", len(np.load(d / "errors.npz")["keep"]))), **{s: met[s] for s in STATS},
                     median_2d=met.get("median_2d"), median_vert=met.get("median_vert"), folder=d))
R = pd.DataFrame(rows)
SCENES = [s for s in ("plain", "rural", "urbandlr") if len(R) and s in set(R["scene"])]


def is_thin(w):
    return w.startswith("thin")


def flight_key(w):
    return (1, int(w[4:])) if is_thin(w) else (0, ORDER.index(w) if w in ORDER else len(ORDER))


def music_val(sc, wp):
    m = music(sc, wp, "val", whole=wp == "lawn20x20")
    return None if m is None else m[1]


print(f"{len(R)} networks on the val sources" + (f": {', '.join(f'{s} {(R.scene == s).sum()}' for s in SCENES)}" if len(R) else
      " yet (bash slurm/chain.sh 3 slurm/final.sh <scene> --all-models --val, after validation.sh)"))
"""),
    ("md", r"""
## 1. Table
For every scene, height and flight: the networks and MUSIC4 (`localized`: its share of the val sources; the networks
localize every source). Errors in metres; `median_2d` and `median_vert`: median of the horizontal and of the vertical
error.
"""),
    ("code", when("len(R)", "no network on the val sources yet", r"""
T = R.drop(columns=["folder", "scenario", "pipeline", "head"]).assign(localized=1.0)
mus = []
for (sc, wp), g in R.groupby(["scenario", "flight"]):
    e = music_val(sc, wp)
    if e is not None:
        loc = e.dropna()
        mus.append(dict(scene=g["scene"].iloc[0], height=g["height"].iloc[0], flight=wp, model="MUSIC4", W=g["W"].iloc[0],
                        localized=len(loc) / len(e), **loc_stats(loc.values)))
T = pd.concat([T, pd.DataFrame(mus)], ignore_index=True)
T["o"] = [flight_key(w) for w in T["flight"]]
T = T.sort_values(["scene", "height", "o", "median"]).drop(columns="o")
T.to_csv(OUT / "table.csv", index=False)
for s in SCENES:
    print(s)
    display(T[T.scene == s].drop(columns="scene").style.format({"localized": "{:.0%}", **{k: "{:.2f}" for k in STATS + ("median_2d", "median_vert")}},
                                                                 na_rep="").hide(axis="index"))
""")),
    ("md", r"""
## 2. Every flight
**What it shows.** For every flight (ablation left out, it has section 3) the median 3D error of every model (colour:
head; square `feat`, circle `csi`) and of MUSIC4 (black cross), logarithmic axis. One figure per scene, the two heights
one above the other. Under the name of the flight its number of waypoints and the share MUSIC4 localizes.
"""),
    ("code", when("len(R)", "no network on the val sources yet", r"""
for s in SCENES:
    hs = [h for h in HEIGHT.values() if ((R.scene == s) & (R.height == h)).any()]
    fig, axes = plt.subplots(len(hs), 1, figsize=(12, 3.8 * len(hs)), squeeze=False)
    for ax, h in zip(axes[:, 0], hs):
        g = R[(R.scene == s) & (R.height == h) & ~R.flight.map(is_thin)]
        fl = sorted(set(g.flight), key=flight_key)
        labels = []
        for i, w in enumerate(fl):
            t = g[g.flight == w]
            for j, (_, r) in enumerate(t.sort_values("model").iterrows()):
                ax.scatter(i + (j - len(t) / 2) * 0.06, r["median"], marker=MK[r.pipeline], color=COL[r["head"]], s=28, zorder=3,
                           label=r.model if i == 0 else None)
            e = music_val(t.scenario.iloc[0], w)
            share = ""
            if e is not None and e.notna().any():
                ax.scatter(i, np.nanmedian(e), marker="x", color="k", s=50, zorder=4, label="MUSIC4" if i == 0 else None)
                share = f", {e.notna().mean():.0%}"
            labels.append(f"{w}\n{t.W.iloc[0]} wp{share}")
        ax.set_xticks(range(len(fl))); ax.set_xticklabels(labels, fontsize=8)
        ax.set(yscale="log", ylabel="median 3D error [m]", title=f"{s}, {h}"); plain_log(ax.yaxis); ax.grid(True, which="both", alpha=0.3)
    h_, l_ = axes[0, 0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="upper center", ncol=9, fontsize=8, bbox_to_anchor=(0.5, 0.0), frameon=False)
    plt.tight_layout(); save(fig, f"flights_{s}.png"); plt.show()
""")),
    ("md", r"""
## 3. Ablation on the number of waypoints
**What it shows.** At 20 m, the median 3D error against the number of waypoints, from the whole serpentine to the 4
corners, one curve per model (colour: head, solid `feat`, dashed `csi`) and MUSIC4 (black), logarithmic axes. Where
two curves cross, the better model changes with the number of waypoints.
"""),
    ("code", when("len(R) and R.flight.map(is_thin).any()", "no level of the ablation on the val sources yet", r"""
fig, axes = plt.subplots(1, len(SCENES), figsize=(5.4 * len(SCENES), 4.6), squeeze=False)
for ax, s in zip(axes[0], SCENES):
    g = R[(R.scene == s) & (R.height == "20 m") & (R.flight.map(is_thin) | R.flight.isin(["lawn20x20", "lawn40x40", "corners"]))]
    g = g.drop_duplicates(["model", "W"])                      # thin2 and lawn40x40 are the same flight in plain and rural
    for m, t in g.groupby("model"):
        t = t.sort_values("W")
        ax.plot(t.W, t["median"], marker=MK[t.pipeline.iloc[0]], ms=4, color=COL[t["head"].iloc[0]], ls=LS[t.pipeline.iloc[0]], label=m)
    mu = []
    for w, W in g.drop_duplicates("W")[["flight", "W"]].values:
        e = music_val(f"{s}_lawn", w)
        if e is not None and e.notna().any():
            mu.append((W, np.nanmedian(e)))
    if mu:
        x, y = zip(*sorted(mu))
        ax.plot(x, y, "x-", color="k", label="MUSIC4")
    ax.set(xscale="log", yscale="log", xlabel="waypoints", title=s); plain_log(ax.xaxis); plain_log(ax.yaxis)
    ax.grid(True, which="both", alpha=0.3)
axes[0, 0].set_ylabel("median 3D error [m]")
h_, l_ = axes[0, 0].get_legend_handles_labels()
fig.legend(h_, l_, loc="upper center", ncol=9, fontsize=8, bbox_to_anchor=(0.5, 0.0), frameon=False)
plt.tight_layout(); save(fig, "ablation.png"); plt.show()
""")),
    ("md", r"""
## 4. The best model of every flight
For every flight the model with the lowest median, then every other model against it (paired bootstrap of the
difference of the medians on the same sources, the 5% divided by the number of comparisons of the flight):
`equivalent` are the models whose interval contains 0, so the best one is not really better than them. Last, the best
model against MUSIC4 on the sources MUSIC4 localizes (**better** where the interval is all below 0).
"""),
    ("code", when("len(R)", "no network on the val sources yet", r"""
rows = []
for (sc, h, w), g in R.groupby(["scenario", "height", "flight"]):
    g = g.sort_values("median")
    best = g.iloc[0]
    eb = errors(best.folder)
    equal = []
    for _, r in g.iloc[1:].iterrows():
        e = errors(r.folder)
        ids = e.index.intersection(eb.index)
        d, (a, b) = paired_bootstrap(e[ids].values, eb[ids].values, alpha=0.05 / max(len(g) - 1, 1))
        if a <= 0:
            equal.append(r.model)
    row = dict(scene=best.scene, height=h, flight=w, W=best.W, best=best.model, median=best["median"], equivalent=", ".join(equal) or "none")
    m = music_val(sc, w)
    if m is not None and m.notna().sum() > 1:
        ids = m.dropna().index.intersection(eb.index)
        d, (a, b) = paired_bootstrap(eb[ids].values, m[ids].values)
        row.update(music_median=np.nanmedian(m), music_localized=m.notna().mean(), **{"best - MUSIC4 [m]": f"{d:+.2f} [{a:+.2f}, {b:+.2f}]"},
                   against_music="better" if b < 0 else "worse" if a > 0 else "no significant difference")
    rows.append(row)
B = pd.DataFrame(rows)
B["o"] = [flight_key(w) for w in B.flight]
B = B.sort_values(["scene", "height", "o"]).drop(columns="o")
B.to_csv(OUT / "best.csv", index=False)
display(B.style.format({"median": "{:.2f}", "music_median": "{:.2f}", "music_localized": "{:.0%}"}, na_rep="").hide(axis="index"))
""")),
    ("md", r"""
## 5. Summary
For every scene and height a map with the flights as rows (from the most waypoints to the fewest) and the models as
columns: the median of the model over the best median of the flight (1.00 the best one, 1.20 a median 20% higher).
A column that stays near 1 is a model good on every flight; a block of rows where another column wins is where the
choice may depend on the flight.
"""),
    ("code", when("len(R)", "no network on the val sources yet", r"""
for s in SCENES:
    hs = [h for h in HEIGHT.values() if ((R.scene == s) & (R.height == h)).any()]
    fig, axes = plt.subplots(1, len(hs), figsize=(6.5 * len(hs), 0.45 * R[R.scene == s].flight.nunique() + 2.5), squeeze=False)
    for ax, h in zip(axes[0], hs):
        g = R[(R.scene == s) & (R.height == h)]
        P = g.pivot_table(index="flight", columns="model", values="median")
        P = P.loc[sorted(P.index, key=lambda w: (-g[g.flight == w].W.iloc[0], flight_key(w)))]
        Q = P.div(P.min(axis=1), axis=0)
        im = ax.imshow(Q.values, cmap="viridis_r", vmin=1, vmax=min(2, np.nanmax(Q.values)), aspect="auto")
        for (i, j), v in np.ndenumerate(Q.values):
            if np.isfinite(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7, color="w" if v > 1.5 else "k")
        ax.set_xticks(range(Q.shape[1])); ax.set_xticklabels(Q.columns, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(Q.shape[0])); ax.set_yticklabels([f"{w} ({g[g.flight == w].W.iloc[0]})" for w in Q.index], fontsize=8)
        ax.set_title(f"{s}, {h}: median / best median of the flight")
        fig.colorbar(im, ax=ax, shrink=0.8)
        Q.to_csv(OUT / f"summary_{s}_{h.replace(' ', '')}.csv")
    plt.tight_layout(); save(fig, f"summary_{s}.png"); plt.show()
""")),
]

nb = {"cells": [dict(cell_type="markdown" if k == "md" else "code", metadata={}, source=t.strip("\n"),
                     **({} if k == "md" else dict(outputs=[], execution_count=None))) for k, t in CELLS],
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
Path(__file__).resolve().parents[1].joinpath("06_trajectories.ipynb").write_text(json.dumps(nb, indent=1))
print(f"06_trajectories written, {len(CELLS)} cells")
