"""
Builds notebooks/08_results.ipynb (run from the repo root: python notebooks/make/make_08_results.py).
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
# 08 Results
Final results on the test sources, which were never used before (`src/charting/common/final.py`). The architecture is the same in every scene, chosen with the cross
validation (`06_validation`), then trained again on the train and val sources with the hyperparameters found on the serpentine of that scene.

1. **The models on the serpentine** of the tuning, against MUSIC4 and the supervised reference (the same architecture taught with all the true positions).
2. **The chosen model on every trajectory**, against MUSIC4 and the supervised reference: both networks are trained again for each flight, with the same hyperparameters.
3. **Error distribution** on every trajectory.

Every flight is flown at 20 m (`lawn`) and at 100 m (`lawn100`, the same nodes and named subsets): the tables have a
column `height`, the figures show one height at a time.

Errors: 3D, mean over the 3 draws of the known sources (5%); the supervised reference has no draws. `median_2d` and
`median_vert`: median of the horizontal and of the vertical error (MUSIC4 is much worse in height than in plan, notebook 03). MUSIC4 uses the same waypoints and does not localize every source: its errors are on the
localized ones only, their share is in `localized`. The comparison is a paired bootstrap on the sources that MUSIC4 localizes, so in its favour; the 5% is divided
by the number of comparisons in the scene. What is not there yet is skipped. Figures and tables are saved in `results/report/results/`.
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

from src.charting.common.report import errors, final_runs, music, music_hv
from src.metrics.metrics import STATS, loc_stats, paired_bootstrap

OUT = ROOT / "results" / "report" / "results"
OUT.mkdir(parents=True, exist_ok=True)
COL = dict(mlp="#0072b2", gru="#d55e00", lstm="#009e73", tf="#cc79a7")      # colour: head
LS = dict(csi="--", feat="-")                                               # line: pipeline
pd.set_option("display.width", 250, "display.max_columns", 50)

RUNS = final_runs()
SCENES = list(dict.fromkeys(RUNS["scene"])) if len(RUNS) else []
if len(RUNS):
    RUNS["flight"] = [w if sc.endswith(("_lawn", "_lawn100")) else sc.split("_")[1] for sc, w in zip(RUNS["scenario"], RUNS["waypoints"])]
    RUNS["height"] = ["100 m" if sc.endswith("_lawn100") else "20 m" for sc in RUNS["scenario"]]
    RUNS["h"] = [int(sc.endswith("_lawn100")) for sc in RUNS["scenario"]]         # 20 m first
    widest = RUNS.groupby("scenario")["W"].transform("max")                 # MUSIC4 with every waypoint has no name in the file
    RUNS["music"] = [music(r["scenario"], r["waypoints"], "test", r["waypoints"] == "lawn20x20" or r["W"] == w and r["waypoints"] == "all")
                     for (_, r), w in zip(RUNS.iterrows(), widest)]
    RUNS["music_hv"] = [music_hv(r["scenario"], r["waypoints"], "test", r["waypoints"] == "lawn20x20" or r["W"] == w and r["waypoints"] == "all")
                        for (_, r), w in zip(RUNS.iterrows(), widest)]


def save(fig, name):
    fig.savefig(OUT / name, dpi=150, facecolor="white", bbox_inches="tight")


def plain_log(a):
    a.set_major_locator(LogLocator(subs=(1, 2, 5)))
    a.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    a.set_minor_formatter(NullFormatter())


def line(r, n):
    # errors of a network, errors of MUSIC4 and their comparison
    m = json.loads((r["folder"] / "metrics.json").read_text())
    out = dict(scene=r["scene"], height=r["height"], flight=r["flight"], waypoints=r["W"], model=r["model"], sources=m["n"], **{s: m[s] for s in STATS},
               median_2d=m.get("median_2d"), median_vert=m.get("median_vert"))
    if r["music"] is not None:
        mu, e = r["music"][1], errors(r["folder"])
        ids = e.index.intersection(mu.index[mu.notna()])
        out.update({f"MUSIC4_{s}": v for s, v in loc_stats(mu).items()}, localized=mu.notna().mean())
        hv = r["music_hv"].dropna()
        out.update(MUSIC4_median_2d=hv["e2d"].median(), MUSIC4_median_vert=hv["ez"].median())
        if len(ids):
            d, ci = paired_bootstrap(e[ids].values, mu[ids].values, alpha=0.05 / n)
            out.update(difference=d, low=ci[0], high=ci[1],
                       compared_with_MUSIC4="no significant difference" if ci[0] <= 0 <= ci[1] else "better" if d < 0 else "worse")
    return out


def table(t, name):
    T = pd.DataFrame([line(r, (t["scene"] == r["scene"]).sum()) for _, r in t.iterrows()])
    T.to_csv(OUT / name, index=False)
    display(T.style.format(precision=2, na_rep="").hide(axis="index"))
    return T


print(f"{len(RUNS)} final networks: " + ", ".join(f"{s} {(RUNS['scene'] == s).sum()} (chosen {RUNS[(RUNS['scene'] == s) & RUNS['chosen']]['model'].iloc[0]})"
      for s in SCENES if len(RUNS[(RUNS["scene"] == s) & RUNS["chosen"]])) if len(RUNS) else "no final model yet (src.charting.common.final)")
MAIN = RUNS[RUNS["main"]] if len(RUNS) else RUNS
CHOSEN = RUNS[RUNS["chosen"]] if len(RUNS) else RUNS
SUP = {(r["scenario"], r["waypoints"]): errors(r["folder"]) for _, r in RUNS[RUNS["supervised"]].iterrows()} if len(RUNS) else {}    # supervised reference
"""),
    ("md", r"""
## 1. The models on the serpentine
All the models if they were trained (`--all-models`), otherwise only the chosen one; the supervised reference if it was trained (`--supervised`). The choice was made before, with the cross validation: the order here
does not change it.
"""),
    ("code", when("len(MAIN)", "no final model on the serpentine yet", r"""
T1 = table(MAIN.sort_values(["scene", "chosen"], ascending=[True, False]), "serpentine.csv")
""")),
    ("code", when("len(MAIN)", "no final model on the serpentine yet", r"""
ss = list(dict.fromkeys(MAIN["scene"]))
fig, axes = plt.subplots(1, len(ss), figsize=(5.2 * len(ss), 4.4), squeeze=False, sharey=True)
for ax, s in zip(axes[0], ss):
    t = MAIN[MAIN["scene"] == s]
    for _, r in t.iterrows():
        p, h = r["model"].split()[-2:]
        e = np.sort(errors(r["folder"]).values)
        ax.plot(e, np.arange(1, len(e) + 1) / len(e), color="#e69f00" if r["supervised"] else COL[h], ls="-" if r["supervised"] else LS[p],
                lw=2.4 if r["chosen"] else 1.3, label=r["model"])
    M = t["music"].iloc[0]
    if M is not None:
        e = np.sort(M[1].dropna().values)
        ax.plot(e, np.arange(1, len(e) + 1) / len(M[1]), color="k", ls=":", lw=1.8, label="MUSIC4")
    ax.set(xscale="log", title=f"{s}, {t['flight'].iloc[0]}", xlabel="3D error [m]", ylim=(0, 1)); plain_log(ax.xaxis); ax.grid(True, which="both", alpha=0.3)
axes[0, 0].set_ylabel("share of the test sources")
hl = {l: a for ax in axes[0] for a, l in zip(*ax.get_legend_handles_labels())}
fig.legend(hl.values(), hl.keys(), loc="upper center", ncol=5, fontsize=8, bbox_to_anchor=(0.5, 0.0), frameon=False)
plt.tight_layout(); save(fig, "serpentine_cdf.png"); plt.show()
""")),
    ("md", r"""
## 2. The chosen model on every trajectory
The network is trained again for every flight, the hyperparameters are always those of the serpentine. First against MUSIC4.
"""),
    ("code", when("len(CHOSEN)", "no final model yet", r"""
T2 = table(CHOSEN.sort_values(["scene", "h", "main", "W"], ascending=[True, True, False, False]), "trajectories.csv")
""")),
    ("md", r"""
Then against the supervised reference, on the same test sources. `difference`: median of the triplets minus that of the supervised, with its interval (paired bootstrap,
the 5% divided by the number of flights of the scene). A positive one is what is paid for not having the positions of all the train sources.
"""),
    ("code", when("len(CHOSEN) and SUP", "no supervised reference on the test sources yet (final --supervised)", r"""
rows = []
both = [r for _, r in CHOSEN.sort_values(["scene", "h", "main", "W"], ascending=[True, True, False, False]).iterrows() if (r["scenario"], r["waypoints"]) in SUP]
for r in both:
    a, b = errors(r["folder"]), SUP[(r["scenario"], r["waypoints"])]
    ids = a.index.intersection(b.index)
    d, ci = paired_bootstrap(a[ids].values, b[ids].values, alpha=0.05 / sum(x["scene"] == r["scene"] for x in both))
    rows.append(dict(scene=r["scene"], height=r["height"], flight=r["flight"], waypoints=r["W"], model=r["model"], sources=len(ids),
                     **{f"triplets_{s}": v for s, v in loc_stats(a[ids].values).items() if s in STATS},
                     **{f"supervised_{s}": v for s, v in loc_stats(b[ids].values).items() if s in STATS}, difference=d, low=ci[0], high=ci[1],
                     triplets_are="no significant difference" if ci[0] <= 0 <= ci[1] else "better" if d < 0 else "worse"))
if rows:
    TS = pd.DataFrame(rows)
    TS.to_csv(OUT / "supervised.csv", index=False)
    display(TS.style.format(precision=2).hide(axis="index"))
else:
    print("no flight with both networks yet")
""")),
    ("code", when("len(CHOSEN)", "no final model yet", r"""
order = CHOSEN.sort_values(["scene", "h", "main", "W"], ascending=[True, True, False, False])
T2["sup"] = [SUP.get((r["scenario"], r["waypoints"])) for _, r in order.iterrows()]
for hh in dict.fromkeys(T2["height"]):
    ss = list(dict.fromkeys(T2[T2["height"] == hh]["scene"]))
    fig, axes = plt.subplots(1, len(ss), figsize=(5.4 * len(ss), 4.4), squeeze=False)
    for ax, s in zip(axes[0], ss):
        t = T2[(T2["scene"] == s) & (T2["height"] == hh)].reset_index(drop=True)
        x = np.arange(len(t))
        for i, e in zip(x, t["sup"]):
            if e is not None:
                st = loc_stats(e.values)
                ax.vlines(i - 0.24, st["median"], st["p90"], color="#e69f00", lw=2)
                ax.plot(i - 0.24, st["median"], "^", color="#e69f00", label="supervised reference, all the positions known")
        ax.vlines(x, t["median"], t["p90"], color="#0072b2", lw=2)
        ax.plot(x, t["median"], "o", color="#0072b2", label="chosen model, median (line up to p90)")
        if "MUSIC4_median" in t:
            ax.vlines(x + 0.24, t["MUSIC4_median"], t["MUSIC4_p90"], color="0.45", lw=2)
            ax.plot(x + 0.24, t["MUSIC4_median"], "s", color="0.45", label="MUSIC4, localized sources only")
            for i, v in zip(x, t["localized"]):
                if np.isfinite(v):
                    ax.annotate(f"{100 * v:.0f}%", (i, 0.01), xycoords=("data", "axes fraction"), ha="center", fontsize=7, color="0.35")
        ax.set_xticks(x, [f"{f} ({w})" for f, w in zip(t["flight"], t["waypoints"])], rotation=45, ha="right", fontsize=8)
        ax.set(yscale="log", title=f"{s}, {hh}, {t['model'][0]}"); plain_log(ax.yaxis); ax.grid(True, which="both", axis="y", alpha=0.3)
    axes[0, 0].set_ylabel("3D error [m]")
    hl = {l: a for ax in axes[0] for a, l in zip(*ax.get_legend_handles_labels())}
    fig.legend(hl.values(), hl.keys(), loc="upper center", ncol=3, fontsize=9, bbox_to_anchor=(0.5, 0.0), frameon=False)
    fig.suptitle(f"Flights at {hh}. In brackets the waypoints; at the bottom the share of the sources that MUSIC4 localizes", x=0.01, ha="left", fontsize=10)
    plt.tight_layout(); save(fig, "trajectories.png" if hh == "20 m" else "trajectories_100m.png"); plt.show()
""")),
    ("md", r"""
## 3. Error distribution on every trajectory
Blue: chosen model. Orange: supervised reference. Dotted: MUSIC4 on the same trajectory, which stops below 1 when some sources are not localized.
"""),
    ("code", when("len(CHOSEN)", "no final model yet", r"""
for s, hh in dict.fromkeys(zip(CHOSEN["scene"], CHOSEN["height"])):
    t = CHOSEN[(CHOSEN["scene"] == s) & (CHOSEN["height"] == hh)].sort_values(["main", "W"], ascending=[False, False])
    c = min(5, len(t)); n = int(np.ceil(len(t) / c))
    fig, axes = plt.subplots(n, c, figsize=(3.3 * c, 3.0 * n), squeeze=False, sharex=True, sharey=True)
    for ax in axes.flat[len(t):]:
        ax.set_axis_off()
    for ax, (_, r) in zip(axes.flat, t.iterrows()):
        e = np.sort(errors(r["folder"]).values)
        ax.plot(e, np.arange(1, len(e) + 1) / len(e), color="#0072b2", lw=1.8)
        if (r["scenario"], r["waypoints"]) in SUP:
            v = np.sort(SUP[(r["scenario"], r["waypoints"])].values)
            ax.plot(v, np.arange(1, len(v) + 1) / len(v), color="#e69f00", lw=1.6)
        if r["music"] is not None:
            m = np.sort(r["music"][1].dropna().values)
            ax.plot(m, np.arange(1, len(m) + 1) / len(r["music"][1]), color="k", ls=":", lw=1.6)
        ax.set(xscale="log", ylim=(0, 1)); ax.set_title(f"{r['flight']} ({r['W']})", fontsize=10); plain_log(ax.xaxis)
        ax.grid(True, which="both", alpha=0.3); ax.tick_params(labelsize=7)
    for ax in axes[:, 0]:
        ax.set_ylabel("share of the sources", fontsize=8)
    fig.supxlabel("3D error [m]", fontsize=9)
    fig.suptitle(f"{s}, flights at {hh}, {t['model'].iloc[0]}", x=0.01, ha="left")
    plt.tight_layout(); save(fig, f"cdf_{s}{'' if hh == '20 m' else '_100m'}.png"); plt.show()
""")),
]

nb = {"cells": [dict(cell_type="markdown" if k == "md" else "code", metadata={}, source=t.strip("\n"),
                     **({} if k == "md" else dict(outputs=[], execution_count=None))) for k, t in CELLS],
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
Path(__file__).resolve().parents[1].joinpath("08_results.ipynb").write_text(json.dumps(nb, indent=1))
print(f"08_results written, {len(CELLS)} cells")
