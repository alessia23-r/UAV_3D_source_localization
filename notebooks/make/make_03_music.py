"""
Builds notebooks/03_music.ipynb (run from the repo root: python notebooks/make/make_03_music.py).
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
# 03 MUSIC4
The model based reference on its own, in every scene and on every flight (`src/music/run.py`): per usable waypoint the
direction of arrival from MUSIC, then the point closest to the lines of the 4 strongest waypoints. A source with fewer
than 4 usable waypoints (estimated SNR above eta) is not localized.

1. **Table** per scene and flight: share of localized sources and the errors of the localized ones (median with its 95%
   bootstrap interval, p90, p95, RMSE, MAE), on the val and on the test sources. Every flight against the whole
   serpentine (`lawn20x20`): paired bootstrap of the median on the sources that both localize.
2. **CDF** of the 3D error per scene, one curve per flight; a curve stops below 1 by the share of sources not localized.
3. **Why a source is not localized**: number of usable waypoints per source on each flight (4 or more: MUSIC4 can try).
4. **Maps**: every source coloured by its 3D error, grey where it is not localized, with the flight on top.

It reads only `results/music/` (written by `slurm/receiver.sh`) and the received files; what is not there yet is
skipped. The medians of two flights are comparable only together with the share of localized sources: a flight that
localizes fewer sources keeps the easy ones. Figures and tables in `results/report/music/`.
"""),
    ("code", r"""
import os, sys, re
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

from src.scene.layout import CONFIG, make
from src.common.waypoints import select
from src.metrics.metrics import STATS, loc_stats, bootstrap_median_ci, paired_bootstrap

SCENES = ["plain", "rural", "urbandlr"]
TRAJ = ["lawn", "lawn100"]                                   # the circle of the screening is in notebooks/preliminary
SETS = ["val", "test"]
MAP_FLIGHTS = ["lawn20x20", "lawn40x40", "lawn100"]          # section 4
OUT = ROOT / "results" / "report" / "music"
OUT.mkdir(parents=True, exist_ok=True)
MDIR = ROOT / "results" / "music"
pd.set_option("display.width", 250, "display.max_columns", 50)


def flight_name(traj, wp):
    return "lawn100" if traj == "lawn100" else wp


def load():
    # every MUSIC4 file of the new flights: (scene, trajectory, set, waypoints) -> per source 3D error, NaN if not localized
    pat = re.compile(rf"({'|'.join(SCENES)})_({'|'.join(TRAJ)})_({'|'.join(SETS)})(?:_(\w+))?\.npz")
    out = {}
    for f in sorted(MDIR.glob("*.npz")):
        m = pat.fullmatch(f.name)
        if m is None or (m.group(4) or "").endswith("elup"):
            continue
        scene, traj, s, wp = m.group(1), m.group(2), m.group(3), m.group(4) or "all"
        if traj == "lawn" and wp == "all":                   # the same waypoints as lawn20x20
            wp = "lawn20x20"
        z = np.load(f)
        e = np.linalg.norm(z["est"] - z["true"], axis=1)
        out[(scene, traj, s, wp)] = dict(ids=z["ids"], true=z["true"], est=z["est"], e=pd.Series(e, index=z["ids"]))
    return out


M = load()
LAY = {}
for scene in SCENES:
    for t in TRAJ:
        try:
            LAY[(scene, t)] = np.load(make(f"{scene}_{t}"))
        except Exception as ex:
            print(f"{scene}_{t}: no layout ({ex})")


def keep(scene, traj, wp):
    # indices of the waypoints of the flight, in flight order
    W = LAY[(scene, traj)]["waypoints"]
    return np.arange(len(W)) if wp == "all" else select(W, wp, f"{scene}_{traj}")


have = sorted({(k[0], k[1]) for k in M})
print(f"{len(M)} MUSIC4 files; scenarios: {', '.join(f'{a}_{b}' for a, b in have) or 'none'}")
for scene in SCENES:
    for t in TRAJ:
        if (scene, t) not in have:
            print(f"{scene}_{t}: no MUSIC4 yet (ray tracing, then slurm/receiver.sh)")
"""),
    ("md", r"""
## 1. Table
`localized`: share of the sources of the set. Errors on the localized sources only. `vs lawn20x20`: median of the flight
minus median of the whole serpentine on the sources that both localize, with its 95% interval; **yes** where the interval
does not contain 0.
"""),
    ("code", when("len(M)", "no MUSIC4 file yet", r"""
ORDER = ["lawn20x20", "lawn40x40", "lawn100", "half", "street", "lshape", "cross", "around6", "perimeter", "square", "corners"]
rows = []
for (scene, traj, s, wp), d in M.items():
    e = d["e"]
    loc = e.dropna()
    st = loc_stats(loc.values)
    lo, hi = bootstrap_median_ci(loc.values) if len(loc) > 1 else (np.nan, np.nan)
    r = dict(scene=scene, flight=flight_name(traj, wp), set=s, W=len(keep(scene, traj, wp)) if (scene, traj) in LAY else np.nan,
             sources=len(e), localized=len(loc) / len(e), **st, ci=f"[{lo:.2f}, {hi:.2f}]")
    ref = M.get((scene, "lawn", s, "lawn20x20"))
    if ref is not None and not (traj == "lawn" and wp == "lawn20x20"):
        both = loc.index.intersection(ref["e"].dropna().index)
        if len(both) > 1:
            dm, (a, b) = paired_bootstrap(e[both].values, ref["e"][both].values)
            r.update({"vs lawn20x20 [m]": f"{dm:+.2f} [{a:+.2f}, {b:+.2f}]", "significant": "yes" if a > 0 or b < 0 else "no"})
    rows.append(r)
T = pd.DataFrame(rows)
T["o"] = [ORDER.index(f) if f in ORDER else len(ORDER) for f in T["flight"]]
T = T.sort_values(["set", "scene", "o"]).drop(columns="o")
T.to_csv(OUT / "music.csv", index=False)
for s in SETS:
    t = T[T["set"] == s].drop(columns="set")
    if len(t):
        print(f"{s} sources")
        display(t.style.format({"localized": "{:.1%}", "W": "{:.0f}", **{k: "{:.2f}" for k in STATS}}, na_rep="").hide(axis="index"))
""")),
    ("md", r"""
## 2. CDF of the 3D error
Test sources. One panel per scene, one curve per flight. Not localized sources count as an infinite error, so a curve
stops at the share of localized sources.
"""),
    ("code", when("any(k[2] == 'test' for k in M)", "no MUSIC4 on the test sources yet", r"""
def plain_log(a):
    a.set_major_locator(LogLocator(subs=(1, 2, 5)))
    a.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    a.set_minor_formatter(NullFormatter())


scenes = [sc for sc in SCENES if any(k[0] == sc and k[2] == "test" for k in M)]
cmap = plt.get_cmap("tab10")
fig, axes = plt.subplots(1, len(scenes), figsize=(5.6 * len(scenes), 4.4), squeeze=False)
for ax, scene in zip(axes[0], scenes):
    keys = sorted([k for k in M if k[0] == scene and k[2] == "test"], key=lambda k: ORDER.index(flight_name(k[1], k[3])) if flight_name(k[1], k[3]) in ORDER else 99)
    for i, k in enumerate(keys):
        e = M[k]["e"].values
        v = np.sort(e[np.isfinite(e)])
        if len(v) == 0:
            continue
        name = flight_name(k[1], k[3])
        ax.plot(v, np.arange(1, len(v) + 1) / len(e), color=cmap(i % 10), lw=2.2 if name == "lawn20x20" else 1.4,
                ls="--" if name == "lawn100" else "-", label=f"{name} ({np.isfinite(e).mean():.0%})")
    ax.set(xscale="log", ylim=(0, 1), xlabel="3D error [m]", title=scene)
    plain_log(ax.xaxis); ax.grid(True, which="both", alpha=0.3)
    ax.legend(loc="upper left", fontsize=7, title="flight (localized)", title_fontsize=7)
axes[0, 0].set_ylabel("share of the sources")
plt.tight_layout(); fig.savefig(OUT / "cdf_test.png", dpi=150, facecolor="white", bbox_inches="tight"); plt.show()
""")),
    ("md", r"""
## 3. Why a source is not localized
Test sources. For every flight, the share of sources with 0, 1, 2, 3 and 4 or more usable waypoints (estimated SNR
above eta). MUSIC4 needs at least 4: the last column is the most it can localize; the rest of the gap to `localized`
comes from estimates that do not converge.
"""),
    ("code", when("any(k[2] == 'test' for k in M)", "no MUSIC4 on the test sources yet", r"""
from src.receiver.make_received import out_path
from src.charting.common.data import load_received

rows = []
for scene in SCENES:
    for traj in TRAJ:
        sc = f"{scene}_{traj}"
        keys = [k for k in M if k[0] == scene and k[1] == traj and k[2] == "test"]
        if not keys:
            continue
        if not out_path(sc, 1).exists():
            print(f"{sc}: no received file here, skipped")
            continue
        mask = load_received(sc)["mask"]
        for k in keys:
            ids, kk = M[k]["ids"], keep(scene, traj, k[3])
            n = np.minimum(mask[ids][:, kk].sum(1), 4)
            h = np.bincount(n, minlength=5) / len(n)
            rows.append(dict(scene=scene, flight=flight_name(traj, k[3]), W=len(kk), **{f"{i} usable": h[i] for i in range(4)},
                             **{"4+ usable": h[4], "localized": np.isfinite(M[k]["e"].values).mean()}))
if rows:
    U = pd.DataFrame(rows)
    U["o"] = [ORDER.index(f) if f in ORDER else len(ORDER) for f in U["flight"]]
    U = U.sort_values(["scene", "o"]).drop(columns="o")
    U.to_csv(OUT / "usable.csv", index=False)
    display(U.style.format({c: "{:.1%}" for c in U.columns if "usable" in c or c == "localized"}).hide(axis="index"))
""")),
    ("md", r"""
## 4. Maps of the error
Test sources coloured by their 3D error (colour scale clipped at the p95 of each panel), grey where MUSIC4 does not
localize them; the flight in black, the star is its first waypoint. One row per scene, one column per flight in
`MAP_FLIGHTS`.
"""),
    ("code", when("any(k[2] == 'test' for k in M)", "no MUSIC4 on the test sources yet", r"""
panels = [(scene, f) for scene in SCENES for f in MAP_FLIGHTS
          if (scene, "lawn100" if f == "lawn100" else "lawn", "test", "all" if f == "lawn100" else f) in M]
scenes = list(dict.fromkeys(p[0] for p in panels))
cols = [f for f in MAP_FLIGHTS if any(p[1] == f for p in panels)]
fig, axes = plt.subplots(len(scenes), len(cols), figsize=(5.2 * len(cols), 4.8 * len(scenes)), squeeze=False)
for a in axes.flat:
    a.set_axis_off()
for scene, f in panels:
    traj, wp = ("lawn100", "all") if f == "lawn100" else ("lawn", f)
    a = axes[scenes.index(scene), cols.index(f)]; a.set_axis_on()
    d = M[(scene, traj, "test", wp)]
    e, P = d["e"].values, d["true"]
    ok = np.isfinite(e)
    a.scatter(P[~ok, 0], P[~ok, 1], s=2, c="0.75")
    sc_ = a.scatter(P[ok, 0], P[ok, 1], s=2, c=e[ok], cmap="viridis", vmin=0, vmax=np.percentile(e[ok], 95) if ok.any() else 1)
    W = LAY[(scene, traj)]["waypoints"][keep(scene, traj, wp)]
    a.plot(W[:, 0], W[:, 1], "-o", c="k", lw=0.8, ms=2.5)
    a.plot(*W[0, :2], "*", c="k", ms=12)
    plt.colorbar(sc_, ax=a, shrink=0.7, label="3D error [m]")
    a.set_aspect("equal"); a.set_xticks([]); a.set_yticks([])
    a.set_title(f"{scene}: {f}, {len(W)} wp, localized {ok.mean():.0%}, median {np.median(e[ok]) if ok.any() else np.nan:.2f} m", fontsize=10)
plt.tight_layout(); fig.savefig(OUT / "maps_test.png", dpi=150, facecolor="white", bbox_inches="tight"); plt.show()
""")),
]

nb = {"cells": [dict(cell_type="markdown" if k == "md" else "code", metadata={}, source=t.strip("\n"),
                     **({} if k == "md" else dict(outputs=[], execution_count=None))) for k, t in CELLS],
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
Path(__file__).resolve().parents[1].joinpath("03_music.ipynb").write_text(json.dumps(nb, indent=1))
print(f"03_music written, {len(CELLS)} cells")
