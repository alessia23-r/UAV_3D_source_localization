"""
Builds notebooks/10_knn.ipynb (run from the repo root: python notebooks/make/make_09_knn.py).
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
# 10 kNN fingerprinting
The classical reference without a network (`src/charting/common/knn.py`). Every source has a **fingerprint**: the
input of a charting pipeline (`csi`: the whole CSI of every waypoint; `feat`: covariance and ADP), standardised with
the train statistics, zero on the waypoints that do not receive it, all the waypoints in one vector. A source is
localized at the **mean position of the k known sources with the nearest fingerprint** (Euclidean distance). Nothing is
trained: the database of the known sources is the whole model, so it is computed once and compared with every model.

**Known sources.** A share of the train sources, from 1% to all of them, with the same draws as the calibration of the
charting (3 draws, the same seeds): at **5%** kNN has exactly the known sources of the charting models, at **100%** it
has every position as the supervised reference.

**k.** One value for every scene, flight, fingerprint and share of known sources, **k = 5**, chosen on the val sources
among 1, 2, 3, 5, 8, 13, 20, 30 (section 1). A fixed k is a design choice: k = 5 is a classical value of the first
fingerprinting systems, while reviews of kNN tune k on every dataset, so section 1 also shows how much the fixed k
costs against the best k of every case. Everything after section 1 uses k = 5. The test sources are localized once,
the database being train + val as for the final models.

**Sections**
1. Choice of k on the val sources.
2. Val sources: the error against the share of known sources.
3. Test sources: the error against the share of known sources.
4. Test sources: kNN against the charting models at 5% and the supervised reference at 100%, with verdicts.

**Statistics.** Errors: 3D, mean over the 3 draws of the known sources. A comparison is a paired bootstrap of the
difference of the medians on the same sources, **significant** when its 95% interval does not contain 0. What is not
there yet is skipped. Figures and tables in `results/report/knn/`.

To run: `sbatch slurm/knn.sh plain` (val sources, every flight of the scene, csi and feat), then after the final
models `sbatch slurm/knn.sh plain --test`.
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
from IPython.display import display

from src.charting.common.knn import OUT as KNN, FRACS, K, KS
from src.charting.common.report import errors, final_runs
from src.metrics.metrics import bootstrap_median_ci, paired_bootstrap

OUT = ROOT / "results" / "report" / "knn"
OUT.mkdir(parents=True, exist_ok=True)
MAIN = "lawn20x20"                                                    # the serpentine of the tuning
SCENARIOS = [s for s in ("plain_lawn", "rural_lawn", "urbandlr_lawn") if (KNN / s / MAIN).exists()]
COL = dict(plain_lawn="C0", rural_lawn="C2", urbandlr_lawn="C3")
LS = dict(csi="--", feat="-")


def metrics(sc, wp, pipe, tag, kind=""):
    f = KNN / sc / wp / pipe / f"metrics_{tag}{'_' + kind if kind else ''}.csv"
    return pd.read_csv(f) if f.exists() else None


def knn_errors(sc, wp, pipe, tag, frac):
    z = np.load(KNN / sc / wp / pipe / f"eval_{tag}_f{frac:g}.npz")
    return pd.Series(z["e3d"].mean(0), index=z["ids"])


def versus(e, ref):
    both = e.index.intersection(ref.index)
    dm, (a, b) = paired_bootstrap(e[both].values, ref[both].values)
    return dm, a, b, "no significant difference" if a <= 0 <= b else ("better" if b < 0 else "worse")


VAL = any(metrics(sc, MAIN, p, "val") is not None for sc in SCENARIOS for p in ("csi", "feat"))
GRID = [pd.read_csv(f).assign(scenario=f.parts[-4], flight=f.parts[-3], fingerprint=f.parts[-2])
        for f in sorted(KNN.glob("*/*/*/val_grid.csv"))]
GRID = pd.concat(GRID) if GRID else pd.DataFrame()
if len(GRID):                                                         # median of every k over the best one of the same case
    GRID["ratio"] = GRID["median"] / GRID.groupby(["scenario", "flight", "fingerprint", "frac"])["median"].transform("min")
TEST = any(metrics(sc, MAIN, p, "test") is not None for sc in SCENARIOS for p in ("csi", "feat"))
print(f"kNN on the serpentine: {', '.join(SCENARIOS) or 'nothing yet'}; val {'yes' if VAL else 'no'}, test {'yes' if TEST else 'no'}")
"""),
    ("md", r"""
## 1. Choice of k
**What it shows.** On the val sources, the median 3D error against k on the serpentine of every scene (columns), for the
two fingerprints (rows) and every share of known sources (colour), logarithmic axes. Then, over all the cases (every
scene, flight at 20 and 100 m, fingerprint and share), how much the median of each fixed k is above the best k of the
same case: 1.00 means no loss. The k with the smallest mean ratio is the one used everywhere after this section.

**How to read it.** A curve that falls with k wants more neighbours (many known sources close to each other), one that
rises wants fewer. A fixed k cannot follow every case: the ratio says what it costs on average.
"""),
    ("code", when("len(GRID)", "no grid of k yet (sbatch slurm/knn.sh <scene>)", r"""
g = GRID[GRID["flight"] == MAIN]
scs = [s for s in SCENARIOS if s in set(g["scenario"])]
fig, axes = plt.subplots(2, len(scs), figsize=(4.6 * len(scs), 7.4), squeeze=False)
cmap = plt.get_cmap("viridis")
for i, p in enumerate(("csi", "feat")):
    for ax, sc in zip(axes[i], scs):
        for j, frac in enumerate(FRACS):
            t = g[(g["scenario"] == sc) & (g["fingerprint"] == p) & (g["frac"] == frac)].sort_values("k")
            ax.plot(t["k"], t["median"], marker="o", ms=3, color=cmap(j / (len(FRACS) - 1)), label=f"{100 * frac:g}% known")
        ax.axvline(K, color="0.5", ls=":", lw=1)
        ax.set(xscale="log", yscale="log", title=f"{sc.split('_')[0]} {p}", xlabel="k" if i == 1 else "")
        ax.set_xticks(KS); ax.set_xticklabels([str(k) for k in KS]); ax.grid(True, which="both", alpha=0.3)
    axes[i, 0].set_ylabel("median 3D error [m]")
axes[0, -1].legend(fontsize=7)
plt.tight_layout(); fig.savefig(OUT / "1_k.png", dpi=150, facecolor="white", bbox_inches="tight"); plt.show()
""")),
    ("code", when("len(GRID)", "no grid of k yet", r"""
by_share = GRID.pivot_table(index="frac", columns="k", values="ratio", aggfunc="mean")
by_scene = GRID.pivot_table(index="scenario", columns="k", values="ratio", aggfunc="mean")
mean = GRID.groupby("k")["ratio"].mean()
by_share.loc["all"] = mean
by_share.to_csv(OUT / "1_k_by_share.csv"); by_scene.to_csv(OUT / "1_k_by_scene.csv")
print(f"{GRID.groupby(['scenario', 'flight', 'fingerprint', 'frac']).ngroups} cases; median of each k over the best k of the case, mean over the cases")
print("by share of known sources (all: every case)")
display(by_share.rename(index=lambda x: x if x == "all" else f"{100 * x:g}%").style.format("{:.2f}"))
print("by scenario")
display(by_scene.style.format("{:.2f}"))
print(f"smallest mean ratio: k = {mean.idxmin()} ({mean.min():.2f}); k used after this section: {K}")
""")),
    ("md", r"""
## 2. Val sources
**What it shows.** The median 3D error of kNN on the val sources against the share of known sources (logarithmic
axis), on the serpentine of every scene (colour) with the two fingerprints (solid `feat`, dashed `csi`), with k = 5.

**How to read it.** The curve says how many known sources kNN needs: the charting models use 5% (dotted line), the
supervised reference all of them. A curve that is still falling at 100% would want more known sources.
"""),
    ("code", when("VAL", "no kNN on the val sources yet (sbatch slurm/knn.sh <scene>)", r"""
fig, ax = plt.subplots(figsize=(8, 4.6))
for sc in SCENARIOS:
    for p in ("csi", "feat"):
        m = metrics(sc, MAIN, p, "val")
        if m is not None:
            ax.plot(100 * m["frac"], m["median"], LS[p], marker="o", ms=4, color=COL[sc], label=f"{sc.split('_')[0]} {p}")
ax.axvline(5, color="0.5", ls=":", lw=1); ax.text(5, ax.get_ylim()[1], " 5%: charting", va="top", fontsize=8, color="0.4")
ax.set_xscale("log"); ax.set_xticks([100 * f for f in FRACS]); ax.set_xticklabels([f"{100 * f:g}%" for f in FRACS])
ax.set(xlabel="known sources (share of the train sources)", ylabel="median 3D error [m]", title="kNN on the val sources, serpentine")
ax.set_ylim(bottom=0); ax.grid(True, alpha=0.3); ax.legend(fontsize=8, ncol=2)
plt.tight_layout(); fig.savefig(OUT / "2_val_by_share.png", dpi=150, facecolor="white", bbox_inches="tight"); plt.show()
""")),
    ("md", r"""
**Table.** For every scene and fingerprint: the share of known sources, their number and the statistics of the 3D error
on the val sources with k = 5, then `centroid`: the median of the trivial reference that does not look at the signal,
every source at the mean position of the known sources. A kNN close to it does not use its fingerprint.
"""),
    ("code", when("VAL", "no kNN on the val sources yet", r"""
T = pd.concat([metrics(sc, MAIN, p, "val").assign(scene=sc.split("_")[0], fingerprint=p) for sc in SCENARIOS for p in ("csi", "feat")
               if metrics(sc, MAIN, p, "val") is not None])
T = T[["scene", "fingerprint", "frac", "known", "k", "median", "p90", "p95", "rmse", "mae"]]
C0 = pd.concat([metrics(sc, MAIN, p, "val", "centroid").assign(scene=sc.split("_")[0], fingerprint=p) for sc in SCENARIOS for p in ("csi", "feat")
                if metrics(sc, MAIN, p, "val", "centroid") is not None])
if len(C0):
    T = T.merge(C0.rename(columns={"median": "centroid"})[["scene", "fingerprint", "frac", "centroid"]], on=["scene", "fingerprint", "frac"], how="left")
T.to_csv(OUT / "2_val.csv", index=False)
display(T.style.format({"frac": "{:.0%}", "median": "{:.2f}", "p90": "{:.2f}", "p95": "{:.2f}", "rmse": "{:.2f}", "mae": "{:.2f}", "centroid": "{:.2f}"},
                       na_rep="").hide(axis="index"))
""")),
    ("md", r"""
## 3. Test sources
**What it shows.** The same curve on the test sources (database: train + val sources), with k = 5 and the 95% interval
of the median.
"""),
    ("code", when("TEST", "no kNN on the test sources yet (after the final models: sbatch slurm/knn.sh <scene> --test)", r"""
fig, ax = plt.subplots(figsize=(8, 4.6))
for sc in SCENARIOS:
    for p in ("csi", "feat"):
        if metrics(sc, MAIN, p, "test") is None:
            continue
        v = [(100 * f, np.median(e), *bootstrap_median_ci(e.values)) for f in FRACS for e in [knn_errors(sc, MAIN, p, "test", f)]]
        x, m, lo, hi = map(np.array, zip(*v))
        ax.errorbar(x, m, yerr=[m - lo, hi - m], fmt=LS[p], marker="o", ms=4, capsize=3, color=COL[sc], label=f"{sc.split('_')[0]} {p}")
ax.axvline(5, color="0.5", ls=":", lw=1)
ax.set_xscale("log"); ax.set_xticks([100 * f for f in FRACS]); ax.set_xticklabels([f"{100 * f:g}%" for f in FRACS])
ax.set(xlabel="known sources (share of the train + val sources)", ylabel="median 3D error [m]", title="kNN on the test sources, serpentine")
ax.set_ylim(bottom=0); ax.grid(True, alpha=0.3); ax.legend(fontsize=8, ncol=2)
plt.tight_layout(); fig.savefig(OUT / "3_test_by_share.png", dpi=150, facecolor="white", bbox_inches="tight"); plt.show()
""")),
    ("md", r"""
## 4. kNN against the networks, test sources
**What it shows.** On every flight where there are final models: every charting model (5% known sources) against kNN
at 5% with the same fingerprint (`csi` models against kNN `csi`, `feat` against `feat`), and the supervised reference
(all positions) against kNN at 100%. Paired on the same test sources.

**How to read it.** `difference` is the median of the network minus that of kNN with k = 5: negative and **better** means
the network localizes better than the classical method with the same information. `centroid`: the median of every source
placed at the mean position of the same known sources, the floor of a method that does not use the signal.
"""),
    ("code", when("TEST", "no kNN on the test sources yet", r"""
R = final_runs()
rows = []
for _, r in R.iterrows():
    sup = bool(r["supervised"])
    frac = 1.0 if sup else 0.05
    pipe = Path(r["folder"]).name.split("_")[-2]                     # feat_gru or supervised_feat_gru
    if metrics(r["scenario"], r["waypoints"], pipe, "test") is None:
        continue
    e, k = errors(r["folder"]), knn_errors(r["scenario"], r["waypoints"], pipe, "test", frac)
    dm, a, b, v = versus(e, k)
    c = KNN / r["scenario"] / r["waypoints"] / pipe / f"eval_test_centroid_f{frac:g}.npz"
    rows.append(dict(scene=r["scene"], scenario=r["scenario"], flight=r["waypoints"], model=r["model"], known=f"{frac:.0%}",
                     network=np.median(e), knn=np.median(k), difference=dm, ci=f"[{a:+.2f}, {b:+.2f}]", verdict=v,
                     centroid=np.median(np.load(c)["e3d"].mean(0)) if c.exists() else np.nan))
C = pd.DataFrame(rows)
if len(C):
    C.to_csv(OUT / "4_networks_vs_knn.csv", index=False)
    display(C.style.format({"network": "{:.2f}", "knn": "{:.2f}", "difference": "{:+.2f}", "centroid": "{:.2f}"}, na_rep="").hide(axis="index"))
else:
    print("no final model on a flight with kNN yet")
""")),
]

nb = {"cells": [dict(cell_type="markdown" if k == "md" else "code", metadata={}, source=t.strip("\n"),
                     **({} if k == "md" else dict(outputs=[], execution_count=None))) for k, t in CELLS],
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
Path(__file__).resolve().parents[1].joinpath("10_knn.ipynb").write_text(json.dumps(nb, indent=1))
print(f"10_knn written, {len(CELLS)} cells")
