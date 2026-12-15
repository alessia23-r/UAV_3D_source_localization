"""
Builds notebooks/09_knn.ipynb (run from the repo root: python notebooks/make/make_09_knn.py).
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
# 09 kNN fingerprinting
The classical reference without a network (`src/charting/common/knn.py`). Every source has a **fingerprint**: the
input of a charting pipeline (`csi`: the whole CSI of every waypoint; `feat`: covariance and ADP), standardised with
the train statistics, zero on the waypoints that do not receive it, all the waypoints in one vector. A source is
localized at the **mean position of the k known sources with the nearest fingerprint** (Euclidean distance). Nothing is
trained: the database of the known sources is the whole model, so it is computed once and compared with every model.

**Known sources.** A share of the train sources, from 1% to all of them, with the same draws as the calibration of the
charting (3 draws, the same seeds): at **5%** kNN has exactly the known sources of the charting models, at **100%** it
has every position as the supervised reference.

**k.** Fixed, **k = 5** everywhere. It was chosen on the val sources: among 1, 2, 3, 5, 8, 13, 20, 30 it is the value whose
median stays closest to the best one of every case (scene, flight, fingerprint, share), 9-17% above it on average,
with k = 3 almost equal. A fixed k is a design choice: the classical value of the first fingerprinting systems, while
reviews of kNN tune k on every dataset. So the k chosen case by case on the val sources (`k val`) is kept next to it as
a reference, to show how much the fixed k costs. The test sources are localized once with each, the database being
train + val as for the final models.

**Sections**
1. Val sources: the error against the share of known sources, and the k chosen.
2. Test sources: the error against the share of known sources.
3. Test sources: kNN against the charting models at 5% and the supervised reference at 100%, with verdicts.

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

from src.charting.common.knn import OUT as KNN, FRACS
from src.charting.common.report import errors, final_runs
from src.metrics.metrics import bootstrap_median_ci, paired_bootstrap

OUT = ROOT / "results" / "report" / "knn"
OUT.mkdir(parents=True, exist_ok=True)
MAIN = "lawn20x20"                                                    # the serpentine of the tuning
SCENARIOS = [s for s in ("plain_lawn", "rural_lawn", "urbandlr_lawn") if (KNN / s / MAIN).exists()]
COL = dict(plain_lawn="C0", rural_lawn="C2", urbandlr_lawn="C3")
LS = dict(csi="--", feat="-")


def metrics(sc, wp, pipe, tag):
    f = KNN / sc / wp / pipe / f"metrics_{tag}.csv"
    return pd.read_csv(f) if f.exists() else None


def metrics_kval(sc, wp, pipe, tag):
    f = KNN / sc / wp / pipe / f"metrics_{tag}_kval.csv"
    return pd.read_csv(f) if f.exists() else None


def knn_errors(sc, wp, pipe, tag, frac, kval=False):
    z = np.load(KNN / sc / wp / pipe / f"eval_{tag}_{'kval_' if kval else ''}f{frac:g}.npz")
    return pd.Series(z["e3d"].mean(0), index=z["ids"])


def versus(e, ref):
    both = e.index.intersection(ref.index)
    dm, (a, b) = paired_bootstrap(e[both].values, ref[both].values)
    return dm, a, b, "no significant difference" if a <= 0 <= b else ("better" if b < 0 else "worse")


VAL = any(metrics(sc, MAIN, p, "val") is not None for sc in SCENARIOS for p in ("csi", "feat"))
TEST = any(metrics(sc, MAIN, p, "test") is not None for sc in SCENARIOS for p in ("csi", "feat"))
print(f"kNN on the serpentine: {', '.join(SCENARIOS) or 'nothing yet'}; val {'yes' if VAL else 'no'}, test {'yes' if TEST else 'no'}")
"""),
    ("md", r"""
## 1. Val sources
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
plt.tight_layout(); fig.savefig(OUT / "1_val_by_share.png", dpi=150, facecolor="white", bbox_inches="tight"); plt.show()
""")),
    ("md", r"""
**Table.** For every scene and fingerprint: the share of known sources, their number, the statistics of the 3D error on
the val sources with k = 5, then the k chosen case by case on the val sources and its median (`k val`, `median k val`).
"""),
    ("code", when("VAL", "no kNN on the val sources yet", r"""
T = pd.concat([metrics(sc, MAIN, p, "val").assign(scene=sc.split("_")[0], fingerprint=p) for sc in SCENARIOS for p in ("csi", "feat")
               if metrics(sc, MAIN, p, "val") is not None])
V = pd.concat([metrics_kval(sc, MAIN, p, "val").assign(scene=sc.split("_")[0], fingerprint=p) for sc in SCENARIOS for p in ("csi", "feat")
               if metrics_kval(sc, MAIN, p, "val") is not None])
V = V.rename(columns={"k": "k val", "median": "median k val"})[["scene", "fingerprint", "frac", "k val", "median k val"]]
T = T[["scene", "fingerprint", "frac", "known", "k", "median", "p90", "p95", "rmse", "mae"]].merge(V, on=["scene", "fingerprint", "frac"])
T.to_csv(OUT / "1_val.csv", index=False)
display(T.style.format({"frac": "{:.0%}", "median": "{:.2f}", "p90": "{:.2f}", "p95": "{:.2f}", "rmse": "{:.2f}", "mae": "{:.2f}",
                        "median k val": "{:.2f}"}).hide(axis="index"))
""")),
    ("md", r"""
## 2. Test sources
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
plt.tight_layout(); fig.savefig(OUT / "2_test_by_share.png", dpi=150, facecolor="white", bbox_inches="tight"); plt.show()
""")),
    ("md", r"""
## 3. kNN against the networks, test sources
**What it shows.** On every flight where there are final models: every charting model (5% known sources) against kNN
at 5% with the same fingerprint (`csi` models against kNN `csi`, `feat` against `feat`), and the supervised reference
(all positions) against kNN at 100%. Paired on the same test sources.

**How to read it.** `difference` is the median of the network minus that of kNN with k = 5: negative and **better** means
the network localizes better than the classical method with the same information. `knn k val` is the median of kNN with
the k chosen on the val sources, the stronger reference.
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
    kv = knn_errors(r["scenario"], r["waypoints"], pipe, "test", frac, kval=True)
    dm, a, b, v = versus(e, k)
    rows.append(dict(scene=r["scene"], scenario=r["scenario"], flight=r["waypoints"], model=r["model"], known=f"{frac:.0%}",
                     network=np.median(e), knn=np.median(k), difference=dm, ci=f"[{a:+.2f}, {b:+.2f}]", verdict=v,
                     **{"knn k val": np.median(kv)}))
C = pd.DataFrame(rows)
if len(C):
    C.to_csv(OUT / "3_networks_vs_knn.csv", index=False)
    display(C.style.format({"network": "{:.2f}", "knn": "{:.2f}", "difference": "{:+.2f}", "knn k val": "{:.2f}"}).hide(axis="index"))
else:
    print("no final model on a flight with kNN yet")
""")),
]

nb = {"cells": [dict(cell_type="markdown" if k == "md" else "code", metadata={}, source=t.strip("\n"),
                     **({} if k == "md" else dict(outputs=[], execution_count=None))) for k, t in CELLS],
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
Path(__file__).resolve().parents[1].joinpath("09_knn.ipynb").write_text(json.dumps(nb, indent=1))
print(f"09_knn written, {len(CELLS)} cells")
