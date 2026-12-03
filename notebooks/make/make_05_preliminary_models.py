"""
Builds notebooks/05_preliminary_models.ipynb (run from the repo root: python notebooks/make/make_05_preliminary_models.py).
Edit the cells here, not in the notebook: the notebook is rewritten every time. One figure per cell.
"""
import json
from pathlib import Path

CELLS = [
    ("md", r"""
# 05 Preliminary model comparison
The charting architectures side by side: how well they localise and what they cost (parameters, training time).
Preliminary: validation sources only, size M, loss tri, seed 0, the screening budget of 8000 steps; the final
comparison on the test sources comes later in its own notebook.

An architecture is a row encoder (the same small network on the link of every waypoint: `mlp`, `linear`, `cnn`,
`array` or `none`) plus a head across the waypoints (`mlp`, `cnn`, `gru`, `lstm`, `tf`), named `<row>_<head>`
(`src/charting/common/blocks.py`). Every run in `results/charting/` is read again at every *Run All*, so the
tables and figures grow as the runs finish; nothing has to be regenerated.

`WP` in the next cell chooses the runs to compare by the waypoints they used: `"half_right"` (right half of the
circle) or `"all"` (whole circle). MUSIC4 on the same waypoints is the reference line. Figures are saved in
`results/report/models/<WP>/`.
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
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
from IPython.display import display

from src.charting.common.evaluate import load_run
from src.metrics.metrics import paired_bootstrap

WP = "half_right"                                    # "all" or "half_right"
SIZE, LOSS, STEPS = "M", "tri", 8000                 # the screening runs
SCEN = ["plain_circle", "rural_circle", "urbansynth_circle"]
PIPES = ["csi", "feat"]
ROW_COL = {"array": "#2a78d6", "cnn": "#2a9d8f", "mlp": "#d6452a", "linear": "#7b3fbf", "none": "0.45"}
HEAD_MK = {"mlp": "o", "gru": "s", "lstm": "D", "tf": "^", "cnn": "v"}
OUT = ROOT / "results" / "report" / "models" / WP
OUT.mkdir(parents=True, exist_ok=True)
pd.set_option("display.width", 200)


def save(fig, name):
    fig.savefig(OUT / name, dpi=150, facecolor="white", bbox_inches="tight")


def plain_log(ax, axis="x"):
    a = ax.xaxis if axis == "x" else ax.yaxis
    a.set_major_locator(LogLocator(subs=(1, 2, 5)))
    a.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    a.set_minor_formatter(NullFormatter())


def scan():
    # one row per finished charting run (metrics.json), with its config
    rows = []
    for f in sorted((ROOT / "results" / "charting").glob("*/*/*/metrics.json")):
        d = f.parent
        sc, p, name = d.parts[-3], d.parts[-2], d.name
        m = json.loads(f.read_text())
        c = json.loads((d / "config.json").read_text())
        mc = c["model"]
        rows.append(dict(scenario=sc, pipeline=p, run=name, arch=f"{mc['row']}_{mc['head']}", row=mc["row"], head=mc["head"],
                         size=mc["size"], loss="tri_mv" if c["loss"].get("mv", 0) > 0 else "tri",
                         steps=c["train"]["steps"], seed=c["train"]["seed"], eval_set=m.get("eval_set", "val"),
                         waypoints=m.get("waypoints", c.get("waypoints", "all")), W=m.get("W"), n=m["n"],
                         median=m["median"], p90=m["p90"], p95=m["p95"], rmse=m["rmse"], tw=m["tw"], ct=m["ct"], ks=m["ks"],
                         params_M=m["params"] / 1e6, minutes=m["train_s"] / 60))
    return pd.DataFrame(rows)


def music_median(sc):
    f = ROOT / "results" / "music" / f"{sc}_val{'' if WP == 'all' else '_' + WP}.npz"
    if not f.exists():
        return np.nan
    z = np.load(f)
    ok = np.isfinite(z["est"]).all(1)
    return float(np.median(np.linalg.norm(z["est"][ok] - z["true"][ok], axis=1)))


MUSIC = {sc: music_median(sc) for sc in SCEN}
print(f"waypoints {WP}; MUSIC4 median on val: " + ", ".join(f"{sc} {v:.2f} m" for sc, v in MUSIC.items()))
"""),
    ("md", r"""
## Runs found
The screening runs with the chosen waypoints (size M, loss tri, seed 0, 8000 steps, validation). If an
architecture has more than one run in a scenario the first one by name is kept.
"""),
    ("code", r"""
ALL = scan()
if len(ALL):
    R = ALL[(ALL["waypoints"] == WP) & (ALL["size"] == SIZE) & (ALL["loss"] == LOSS) & (ALL["steps"] == STEPS)
            & (ALL["seed"] == 0) & (ALL["eval_set"] == "val") & ALL["scenario"].isin(SCEN)]
    R = R.sort_values("run").drop_duplicates(["scenario", "pipeline", "arch"]).reset_index(drop=True)
else:
    R = ALL
print(f"{len(ALL)} runs in results/charting, {len(R)} in this comparison")
R.pivot_table(index=["pipeline", "arch"], columns="scenario", values="median").round(2) if len(R) else "no run yet"
"""),
    ("md", r"""
## Ranking and cost
Per pipeline: the median 3D error in every scenario, the rank of the architecture in each scenario (1 = lowest
median) and the mean rank over the scenarios it has finished, the mean number of parameters and of training
minutes. `vs best` is the paired bootstrap of the median against the best architecture overall (lowest mean
rank, the same in every scenario) on the sources both localise: "n.s." means not significantly worse, so a tie.
`pareto`: no other architecture has both fewer parameters and a better mean rank.
"""),
    ("code", r"""
def ranking(p):
    t = R[R["pipeline"] == p]
    if not len(t):
        print(f"{p}: no run yet"); return None
    t = t.assign(rank=t.groupby("scenario")["median"].rank())
    T = t.pivot(index="arch", columns="scenario", values="median").add_prefix("median ")
    T["scenarios"] = t.groupby("arch")["scenario"].nunique()
    T["mean rank"] = t.groupby("arch")["rank"].mean()
    T["params_M"] = t.groupby("arch")["params_M"].mean()
    T["minutes"] = t.groupby("arch")["minutes"].mean()
    T = T.sort_values(["scenarios", "mean rank"], ascending=[False, True])
    best = T.index[0]
    for sc in sorted(t["scenario"].unique()):
        col = []
        for a in T.index:
            if a == best:
                col.append("best"); continue
            ra, rb = t[(t["scenario"] == sc) & (t["arch"] == a)], t[(t["scenario"] == sc) & (t["arch"] == best)]
            if not len(ra) or not len(rb):
                col.append(""); continue
            ea, eb = load_run(sc, f"{p}/{ra['run'].iloc[0]}")[0], load_run(sc, f"{p}/{rb['run'].iloc[0]}")[0]
            cm = [s for s in ea if s in eb]
            d, ci = paired_bootstrap([ea[s] for s in cm], [eb[s] for s in cm])
            col.append(f"{d:+.2f} " + ("better" if ci[1] < 0 else "n.s." if ci[0] <= 0 else "worse"))
        T[f"vs best {sc}"] = col
    full = T[T["scenarios"] == T["scenarios"].max()]
    T["pareto"] = [a in full.index and not ((full["params_M"] <= r["params_M"]) & (full["mean rank"] <= r["mean rank"])
                                            & ((full["params_M"] < r["params_M"]) | (full["mean rank"] < r["mean rank"]))).any()
                   for a, r in T.iterrows()]
    complete = int(T["scenarios"].max()) == len(SCEN)
    print(f"\n{p}: best overall {best}" + ("" if complete else "  -- not every scenario finished yet, may change"))
    display(T.round(2))
    return T


RANK = {p: ranking(p) for p in PIPES}
"""),
    ("md", r"""
## Error against parameters
One panel per scenario and pipeline: median 3D error against the number of parameters (log scales). Colour: row
encoder; marker: head. Dashed line: MUSIC4 on the same waypoints. Lower and further left is better.
"""),
    ("code", r"""
def legend_handles(t):
    h = [Line2D([], [], color=ROW_COL.get(r, "k"), marker="o", ls="", label=f"row {r}") for r in sorted(t["row"].unique())]
    h += [Line2D([], [], color="k", marker=HEAD_MK.get(hd, "o"), ls="", mfc="none", label=f"head {hd}") for hd in sorted(t["head"].unique())]
    return h + [Line2D([], [], color="k", ls="--", lw=1, label="MUSIC4")]


if len(R):
    scs = [sc for sc in SCEN if sc in set(R["scenario"])]
    fig, axes = plt.subplots(len(PIPES), len(scs), figsize=(4.8 * len(scs), 3.9 * len(PIPES)), squeeze=False, sharex=True)
    for i, p in enumerate(PIPES):
        for j, sc in enumerate(scs):
            ax, t = axes[i, j], R[(R["pipeline"] == p) & (R["scenario"] == sc)]
            for _, r in t.iterrows():
                ax.scatter(r["params_M"], r["median"], s=60, marker=HEAD_MK.get(r["head"], "o"), color=ROW_COL.get(r["row"], "k"),
                           edgecolors="k", linewidths=0.5, zorder=3)
                ax.annotate(r["arch"], (r["params_M"], r["median"]), xytext=(4, 3), textcoords="offset points", fontsize=7)
            if np.isfinite(MUSIC[sc]):
                ax.axhline(MUSIC[sc], color="k", ls="--", lw=1)
            ax.set(xscale="log", yscale="log", title=f"{p}, {sc}", xlabel="parameters [M]" if i == len(PIPES) - 1 else "",
                   ylabel="median 3D error [m]" if j == 0 else "")
            plain_log(ax, "x"); plain_log(ax, "y"); ax.grid(True, which="both", alpha=0.3)
    fig.legend(handles=legend_handles(R), loc="upper center", ncol=8, fontsize=8, bbox_to_anchor=(0.5, 0.0), frameon=False)
    fig.suptitle(f"Median 3D error against parameters (waypoints {WP}, validation)", x=0.01, ha="left")
    plt.tight_layout(); save(fig, "error_vs_params.png"); plt.show()
"""),
    ("md", r"""
## Mean rank against parameters
All the scenarios together: the mean rank of each architecture against its parameters, one panel per pipeline.
The line joins the Pareto architectures (the best trade-offs between quality and size). Only architectures that
have finished every scenario so far are drawn with a filled marker.
"""),
    ("code", r"""
if len(R) and any(v is not None for v in RANK.values()):
    fig, axes = plt.subplots(1, len(PIPES), figsize=(6.2 * len(PIPES), 4.4), squeeze=False)
    for ax, p in zip(axes[0], PIPES):
        T = RANK[p]
        if T is None:
            ax.set_axis_off(); continue
        full = T["scenarios"] == T["scenarios"].max()
        for a, r in T.iterrows():
            row, head = a.split("_", 1)
            ax.scatter(r["params_M"], r["mean rank"], s=70, marker=HEAD_MK.get(head, "o"),
                       color=ROW_COL.get(row, "k") if full[a] else "none", edgecolors=ROW_COL.get(row, "k"), linewidths=1, zorder=3)
            ax.annotate(a, (r["params_M"], r["mean rank"]), xytext=(5, 3), textcoords="offset points", fontsize=8)
        P = T[T["pareto"]].sort_values("params_M")
        ax.plot(P["params_M"], P["mean rank"], "-", color="0.5", lw=1, zorder=2)
        ax.set(xscale="log", title=f"{p}", xlabel="parameters [M]", ylabel="mean rank over the scenarios (1 = best)")
        ax.invert_yaxis(); plain_log(ax, "x"); ax.grid(True, which="both", alpha=0.3)
    fig.suptitle(f"Quality against size (waypoints {WP}): line = Pareto architectures", x=0.01, ha="left")
    plt.tight_layout(); save(fig, "rank_vs_params.png"); plt.show()
"""),
    ("md", r"""
## Error against training time
The same as the first figure with the training minutes on the horizontal axis (the minutes depend on how busy the
GPU was, so they are only indicative).
"""),
    ("code", r"""
if len(R):
    scs = [sc for sc in SCEN if sc in set(R["scenario"])]
    fig, axes = plt.subplots(len(PIPES), len(scs), figsize=(4.8 * len(scs), 3.9 * len(PIPES)), squeeze=False, sharex=True)
    for i, p in enumerate(PIPES):
        for j, sc in enumerate(scs):
            ax, t = axes[i, j], R[(R["pipeline"] == p) & (R["scenario"] == sc)]
            for _, r in t.iterrows():
                ax.scatter(r["minutes"], r["median"], s=60, marker=HEAD_MK.get(r["head"], "o"), color=ROW_COL.get(r["row"], "k"),
                           edgecolors="k", linewidths=0.5, zorder=3)
                ax.annotate(r["arch"], (r["minutes"], r["median"]), xytext=(4, 3), textcoords="offset points", fontsize=7)
            if np.isfinite(MUSIC[sc]):
                ax.axhline(MUSIC[sc], color="k", ls="--", lw=1)
            ax.set(xscale="log", yscale="log", title=f"{p}, {sc}", xlabel="training time [min]" if i == len(PIPES) - 1 else "",
                   ylabel="median 3D error [m]" if j == 0 else "")
            plain_log(ax, "x"); plain_log(ax, "y"); ax.grid(True, which="both", alpha=0.3)
    fig.legend(handles=legend_handles(R), loc="upper center", ncol=8, fontsize=8, bbox_to_anchor=(0.5, 0.0), frameon=False)
    fig.suptitle(f"Median 3D error against training time (waypoints {WP}, validation)", x=0.01, ha="left")
    plt.tight_layout(); save(fig, "error_vs_time.png"); plt.show()
"""),
    ("md", r"""
## Every run, raw
All the runs in `results/charting/`, whatever their waypoints, size, loss or steps (for instance the tests
without row encoder, `flat_*`).
"""),
    ("code", r"""
cols = ["scenario", "pipeline", "run", "arch", "waypoints", "W", "size", "loss", "steps", "n", "median", "p90", "p95",
        "tw", "ct", "ks", "params_M", "minutes"]
ALL[cols].sort_values(["waypoints", "pipeline", "scenario", "median"]).round(2) if len(ALL) else "no run yet"
"""),
]

nb = {"cells": [dict(cell_type="markdown" if k == "md" else "code", metadata={}, source=t.strip("\n"),
                     **({} if k == "md" else dict(outputs=[], execution_count=None))) for k, t in CELLS],
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
Path(__file__).resolve().parents[1].joinpath("05_preliminary_models.ipynb").write_text(json.dumps(nb, indent=1))
print(f"05_preliminary_models written, {len(CELLS)} cells")
