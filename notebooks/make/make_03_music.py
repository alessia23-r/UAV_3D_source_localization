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

Every flight is flown at two heights, with the same nodes: `lawn` at 20 m and `lawn100` at 100 m (the nodes of `lawn20x20`
and the same named subsets). The figures show the two heights apart, one figure per height; the tables have a column
`height`; only sections 7 and 8 put the two heights side by side, because that is what they compare.

1. **Table** per scene, height and flight: share of localized sources and the errors of the localized ones (median with
   its 95% bootstrap interval, p90, p95, RMSE, MAE), on the val and on the test sources. Every flight against the whole
   serpentine at the same height (`lawn20x20`), and at 100 m against the same flight at 20 m: paired bootstrap of the
   median on the sources that both localize.
2. **CDF** of the 3D error per scene, one curve per flight; a curve stops below 1 by the share of sources not localized.
3. **Why a source is not localized**: number of usable waypoints per source on each flight (4 or more: MUSIC4 can try).
4. **Maps**: the error on the ground in three views: every source, cells of 5 m (discrete, empty cells filled) and a
   Gaussian smoothing (continuous), as in the screening notebook.
5. **Plan and height**: horizontal and vertical error against the distance in plan from the nearest waypoint. The
   flight is planar, so near a waypoint the 4 strongest waypoints see the source from above with nearly parallel
   lines, which cross well in plan and badly in height.
6. **Every flight** on the cells map, one figure per scene and height.
7. **Direction error against the angle from the vertical**: the same flight at 20 and at 100 m.
8. **Every flight at 20 m and at 100 m** side by side; the significance of the difference in its table.
9. **Ablation on the number of waypoints** at 20 m: the serpentine halved again and again (`thin<k>`, nested halvings
   of the 20 m grid, waypoints spread evenly), down to the 4 corners. Sections 1 to 8 leave these levels out.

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
HEIGHT = {"lawn": "20 m", "lawn100": "100 m"}                 # the same nodes and subsets at two heights
SUFFIX = {"lawn": "", "lawn100": "_100m"}                     # of the figure files
SETS = ["val", "test"]
MAP_FLIGHTS = ["lawn20x20", "lawn40x40"]                      # section 4, at each height
OUT = ROOT / "results" / "report" / "music"
OUT.mkdir(parents=True, exist_ok=True)
MDIR = ROOT / "results" / "music"
pd.set_option("display.width", 250, "display.max_columns", 50)


def flight_name(traj, wp):
    return wp                                                 # the height is in HEIGHT[traj]


def load():
    # every MUSIC4 file of the new flights: (scene, trajectory, set, waypoints) -> per source 3D error, NaN if not localized
    # (the levels thin<k> of the ablation go to ABL, section 9)
    pat = re.compile(rf"({'|'.join(SCENES)})_({'|'.join(TRAJ)})_({'|'.join(SETS)})(?:_(\w+))?\.npz")
    out = {}
    for f in sorted(MDIR.glob("*.npz")):
        m = pat.fullmatch(f.name)
        if m is None or (m.group(4) or "").endswith("elup"):
            continue
        scene, traj, s, wp = m.group(1), m.group(2), m.group(3), m.group(4) or "all"
        if wp == "all":                                      # lawn and lawn100: the same waypoints as lawn20x20
            wp = "lawn20x20"
        z = np.load(f)
        d = z["est"] - z["true"]
        out[(scene, traj, s, wp)] = dict(ids=z["ids"], true=z["true"], est=z["est"], e=pd.Series(np.linalg.norm(d, axis=1), index=z["ids"]),
                                         e2d=np.linalg.norm(d[:, :2], axis=1), ez=np.abs(d[:, 2]))
    return out


M = load()
ABL = {k: v for k, v in M.items() if re.fullmatch(r"thin\d+", k[3])}
M = {k: v for k, v in M.items() if k not in ABL}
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
`localized`: share of the sources of the set. Errors on the localized sources only; `median_2d` and `median_vert`: median
of the horizontal and of the vertical error. `vs lawn20x20`: median of the flight minus median of the whole serpentine
at the same height, on the sources that both localize, with its 95% interval; **yes** where the interval does not
contain 0. `vs 20 m` (rows at 100 m): median of the flight at 100 m minus that of the same flight at 20 m, the same way.
"""),
    ("code", when("len(M)", "no MUSIC4 file yet", r"""
ORDER = ["lawn20x20", "lawn40x40", "half", "street", "lshape", "cross", "around6", "perimeter", "square", "corners"]
rows = []
for (scene, traj, s, wp), d in M.items():
    e = d["e"]
    loc = e.dropna()
    st = loc_stats(loc.values)
    lo, hi = bootstrap_median_ci(loc.values) if len(loc) > 1 else (np.nan, np.nan)
    r = dict(scene=scene, height=HEIGHT[traj], flight=flight_name(traj, wp), set=s, W=len(keep(scene, traj, wp)) if (scene, traj) in LAY else np.nan,
             sources=len(e), localized=len(loc) / len(e), **st, ci=f"[{lo:.2f}, {hi:.2f}]",
             median_2d=np.nanmedian(d["e2d"]) if len(loc) else np.nan, median_vert=np.nanmedian(d["ez"]) if len(loc) else np.nan)
    refs = [("vs lawn20x20", M.get((scene, traj, s, "lawn20x20")) if wp != "lawn20x20" else None),
            ("vs 20 m", M.get((scene, "lawn", s, wp)) if traj == "lawn100" else None)]
    for name, ref in refs:
        if ref is None:
            continue
        both = loc.index.intersection(ref["e"].dropna().index)
        if len(both) > 1:
            dm, (a, b) = paired_bootstrap(e[both].values, ref["e"][both].values)
            r.update({f"{name} [m]": f"{dm:+.2f} [{a:+.2f}, {b:+.2f}]", f"{name} significant": "yes" if a > 0 or b < 0 else "no"})
    rows.append(r)
T = pd.DataFrame(rows)
T["o"] = [ORDER.index(f) if f in ORDER else len(ORDER) for f in T["flight"]]
T["h"] = [list(HEIGHT.values()).index(h) for h in T["height"]]
T = T.sort_values(["set", "scene", "h", "o"]).drop(columns=["o", "h"])
T.to_csv(OUT / "music.csv", index=False)
for s in SETS:
    t = T[T["set"] == s].drop(columns="set")
    if len(t):
        print(f"{s} sources")
        display(t.style.format({"localized": "{:.1%}", "W": "{:.0f}", **{k: "{:.2f}" for k in STATS + ("median_2d", "median_vert")}}, na_rep="").hide(axis="index"))
""")),
    ("md", r"""
## 2. CDF of the 3D error
Test sources. One figure per height, one panel per scene, one curve per flight. Not localized sources count as an
infinite error, so a curve stops at the share of localized sources.
"""),
    ("code", when("any(k[2] == 'test' for k in M)", "no MUSIC4 on the test sources yet", r"""
def plain_log(a):
    a.set_major_locator(LogLocator(subs=(1, 2, 5)))
    a.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    a.set_minor_formatter(NullFormatter())


cmap = plt.get_cmap("tab10")
for traj in TRAJ:
    scenes = [sc for sc in SCENES if any(k[0] == sc and k[1] == traj and k[2] == "test" for k in M)]
    if not scenes:
        print(f"{HEIGHT[traj]}: no MUSIC4 on the test sources yet")
        continue
    fig, axes = plt.subplots(1, len(scenes), figsize=(5.6 * len(scenes), 4.4), squeeze=False)
    for ax, scene in zip(axes[0], scenes):
        keys = sorted([k for k in M if k[0] == scene and k[1] == traj and k[2] == "test"],
                      key=lambda k: ORDER.index(k[3]) if k[3] in ORDER else 99)
        for k in keys:
            e = M[k]["e"].values
            v = np.sort(e[np.isfinite(e)])
            if len(v) == 0:
                continue
            i = ORDER.index(k[3]) if k[3] in ORDER else 9                 # the same colour for a flight at both heights
            ax.plot(v, np.arange(1, len(v) + 1) / len(e), color=cmap(i % 10), lw=2.2 if k[3] == "lawn20x20" else 1.4,
                    label=f"{k[3]} ({np.isfinite(e).mean():.0%})")
        ax.set(xscale="log", ylim=(0, 1), xlabel="3D error [m]", title=f"{scene}, {HEIGHT[traj]}")
        plain_log(ax.xaxis); ax.grid(True, which="both", alpha=0.3)
        ax.legend(loc="upper left", fontsize=7, title="flight (localized)", title_fontsize=7)
    axes[0, 0].set_ylabel("share of the sources")
    fig.suptitle(f"MUSIC4, flights at {HEIGHT[traj]}", x=0.01, ha="left")
    plt.tight_layout(); fig.savefig(OUT / f"cdf_test{SUFFIX[traj]}.png", dpi=150, facecolor="white", bbox_inches="tight"); plt.show()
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
            rows.append(dict(scene=scene, height=HEIGHT[traj], flight=flight_name(traj, k[3]), W=len(kk), **{f"{i} usable": h[i] for i in range(4)},
                             **{"4+ usable": h[4], "localized": np.isfinite(M[k]["e"].values).mean()}))
if rows:
    U = pd.DataFrame(rows)
    U["o"] = [ORDER.index(f) if f in ORDER else len(ORDER) for f in U["flight"]]
    U["h"] = [list(HEIGHT.values()).index(h) for h in U["height"]]
    U = U.sort_values(["scene", "h", "o"]).drop(columns=["o", "h"])
    U.to_csv(OUT / "usable.csv", index=False)
    display(U.style.format({c: "{:.1%}" for c in U.columns if "usable" in c or c == "localized"}).hide(axis="index"))
""")),
    ("md", r"""
## 4. Maps of the error
Test sources, one figure per view and height, one row per scene, one column per flight in `MAP_FLIGHTS`, the same
colour scale everywhere (log, 0.2 to 20 m), as in `preliminary/preliminary_results`. Three views:
- **sources**: every source coloured by its 3D error, grey crosses where MUSIC4 does not localize it;
- **cells (discrete)**: mean 3D error of the localized sources in cells of `CELL` m; light blue: cells whose sources are
  all not localized; empty cells filled from the 8 cells around them (more not localized neighbours than measured ones:
  light blue, otherwise the mean of the measured ones), again and again; a cell with less than 10% of its area on
  free ground (off the terrain or in a building) is never filled nor counted as a neighbour;
- **smoothed (continuous)**: at every point of a 1 m grid the mean 3D error of the localized sources weighted by a
  Gaussian of width `SIGMA` m; not localized sources are left out, so look at the cells for them. Far from the sources
  it is the mean of the nearest ones, an estimate and not a measurement.
"""),
    ("code", r"""
from matplotlib.colors import ListedColormap
import shapely
from shapely import contains_xy
from shapely.ops import unary_union
from src.scene.contour import contour, draw as draw_contour

CELL, SIGMA = 5.0, 5.0
LOG_ERR = dict(cmap="magma_r", vmin=np.log10(0.2), vmax=np.log10(20))
ERR_TICKS = [0.2, 0.5, 1, 2, 5, 10, 20]
BLD = {}


def free_ground(scene):
    # the ground (terrain and paved) without the buildings
    if scene not in BLD:
        BLD[scene] = contour(scene)
    c = BLD[scene]
    g = [x for x in (c["terrain"], c["paved"]) if x is not None]
    g = unary_union(g).buffer(1.0) if g else None
    return g.difference(c["buildings"]) if g is not None and c["buildings"] is not None else g


def blocked(scene, ex, ey, keep=0.1):
    # cells with less than `keep` of their area on free ground: never filled nor counted as neighbours
    g = free_ground(scene)
    nx, ny = len(ex) - 1, len(ey) - 1
    if g is None:
        return np.zeros((nx, ny), bool)
    X0, Y0 = np.meshgrid(ex[:-1], ey[:-1], indexing="ij")
    X1, Y1 = np.meshgrid(ex[1:], ey[1:], indexing="ij")
    cells_ = shapely.box(X0.ravel(), Y0.ravel(), X1.ravel(), Y1.ravel())
    share = shapely.area(shapely.intersection(cells_, g)) / shapely.area(cells_)
    return (share < keep).reshape(nx, ny)


def outside(scene, x, y):
    # True inside a building or off the delivered terrain: never coloured
    if scene not in BLD:
        BLD[scene] = contour(scene)
    c, out = BLD[scene], np.zeros(np.shape(x), bool)
    if c["buildings"] is not None:
        out |= contains_xy(c["buildings"], x, y)
    ground = [g for g in (c["terrain"], c["paved"]) if g is not None]
    if ground:
        out |= ~contains_xy(unary_union(ground).buffer(1.0), x, y)
    return out


def err_colorbar(fig, ax, mappable, label):
    cb = fig.colorbar(mappable, ax=ax, shrink=0.8, label=label)
    cb.set_ticks(np.log10(ERR_TICKS)); cb.set_ticklabels([f"{v:g}" for v in ERR_TICKS])


def frame(ax, scene, P, W):
    # contours of the scene, the flight and its waypoints, limits on the sources and the flight
    draw_contour(ax, scene)
    ax.plot(W[:, 0], W[:, 1], "-", color="k", lw=1, zorder=5)
    ax.scatter(W[:, 0], W[:, 1], s=18, marker="^", color="#1f77b4", edgecolors="k", linewidths=0.5, zorder=6)
    xy = np.r_[P[:, :2], W[:, :2]]
    lo, hi = xy.min(0) - 3, xy.max(0) + 3
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])


def cells(ax, scene, P, e, cell=CELL):
    # mean error per cell, light blue where no source is localized, empty cells filled from their neighbours
    xy, ok = P[:, :2], np.isfinite(e)
    x0, y0 = np.floor(xy.min(0) / cell) * cell
    ex, ey = np.arange(x0, xy[:, 0].max() + cell, cell), np.arange(y0, xy[:, 1].max() + cell, cell)
    nx, ny = len(ex) - 1, len(ey) - 1
    ix = np.clip(((xy[:, 0] - x0) // cell).astype(int), 0, nx - 1)
    iy = np.clip(((xy[:, 1] - y0) // cell).astype(int), 0, ny - 1)
    n_all, cnt, tot = np.zeros((nx, ny)), np.zeros((nx, ny)), np.zeros((nx, ny))
    np.add.at(n_all, (ix, iy), 1)
    np.add.at(cnt, (ix[ok], iy[ok]), 1)
    np.add.at(tot, (ix[ok], iy[ok]), e[ok])
    M = np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan)
    lost = (n_all > 0) & (cnt == 0)
    inside = blocked(scene, ex, ey) & (n_all == 0)

    def around(A, pad):                                       # the 8 cells around every cell
        Q = np.pad(A, 1, constant_values=pad)
        return np.stack([Q[1 + i:1 + i + nx, 1 + j:1 + j + ny] for i in (-1, 0, 1) for j in (-1, 0, 1) if i or j])
    while True:
        nb = around(M, np.nan)
        n_meas, n_lost = np.isfinite(nb).sum(0), around(lost, False).sum(0)
        empty = np.isnan(M) & ~lost & ~inside
        to_lost = empty & (n_lost >= n_meas) & (n_lost > 0)
        to_mean = empty & ~to_lost & (n_meas >= 1)
        if not (to_lost | to_mean).any():
            break
        M = np.where(to_mean, np.nansum(nb, 0) / np.maximum(n_meas, 1), M)
        lost = lost | to_lost
    ax.pcolormesh(ex, ey, np.where(lost, 1.0, np.nan).T, cmap=ListedColormap(["#9ecae1"]), zorder=1)
    return ax.pcolormesh(ex, ey, np.log10(M).T, zorder=2, **LOG_ERR)


def smoothed(ax, scene, P, e, sigma=SIGMA, step=1.0):
    # Gaussian kernel mean of the error of the localized sources on a 1 m grid, not inside the buildings nor off the terrain
    ok = np.isfinite(e)
    xy, v = P[ok, :2], e[ok]
    gx, gy = np.arange(xy[:, 0].min(), xy[:, 0].max() + step, step), np.arange(xy[:, 1].min(), xy[:, 1].max() + step, step)
    GX, GY = np.meshgrid(gx, gy)
    G = np.c_[GX.ravel(), GY.ravel()]
    F = np.full(len(G), np.nan)
    for i in range(0, len(G), 2048):
        d2 = ((G[i:i + 2048, None, :] - xy[None]) ** 2).sum(-1)
        w = np.exp(-0.5 * (d2 - d2.min(1, keepdims=True)) / sigma ** 2)
        F[i:i + 2048] = (w * v).sum(1) / w.sum(1)
    F[outside(scene, G[:, 0], G[:, 1])] = np.nan
    return ax.pcolormesh(gx, gy, np.log10(F.reshape(GX.shape)), shading="nearest", zorder=2, **LOG_ERR)


def panels_of(traj):
    # (scene, flight) of MAP_FLIGHTS with MUSIC4 on the test sources at this height
    return [(scene, f) for scene in SCENES for f in MAP_FLIGHTS if (scene, traj, "test", f) in M]


def figure(kind, traj):
    # one figure: kind "sources", "cells" or "smoothed", flights at one height
    panels = panels_of(traj)
    if not panels:
        print(f"{HEIGHT[traj]}: no MUSIC4 on the test sources of MAP_FLIGHTS yet")
        return
    scenes = list(dict.fromkeys(p[0] for p in panels))
    cols = [f for f in MAP_FLIGHTS if any(p[1] == f for p in panels)]
    fig, axes = plt.subplots(len(scenes), len(cols), figsize=(5.4 * len(cols), 4.9 * len(scenes)), squeeze=False)
    for a in axes.flat:
        a.set_axis_off()
    for scene, f in panels:
        wp = f
        a = axes[scenes.index(scene), cols.index(f)]; a.set_axis_on()
        d = M[(scene, traj, "test", wp)]
        e, P = d["e"].values, d["true"]
        W = LAY[(scene, traj)]["waypoints"][keep(scene, traj, wp)]
        ok = np.isfinite(e)
        if kind == "sources":
            pc = a.scatter(P[ok, 0], P[ok, 1], c=np.log10(e[ok]), s=4, zorder=3, **LOG_ERR)
            a.scatter(P[~ok, 0], P[~ok, 1], marker="x", s=8, color="0.6", zorder=3)
        else:
            pc = cells(a, scene, P, e) if kind == "cells" else smoothed(a, scene, P, e)
        frame(a, scene, P, W)
        err_colorbar(fig, a, pc, "3D error [m]" if kind == "sources" else "mean 3D error [m]")
        a.set_title(f"{scene}: {f} at {HEIGHT[traj]}, {len(W)} wp, localized {ok.mean():.0%}, median {np.median(e[ok]) if ok.any() else np.nan:.2f} m", fontsize=10)
    what = {"sources": "every test source (grey crosses: not localized)",
            "cells": f"mean 3D error in cells of {CELL:g} x {CELL:g} m, empty cells filled from the neighbours (light blue: not localized)",
            "smoothed": f"Gaussian smoothing of the 3D error of the localized sources, width {SIGMA:g} m"}[kind]
    fig.suptitle(f"MUSIC4, flights at {HEIGHT[traj]}, {what}; grey: buildings", x=0.01, ha="left")
    plt.tight_layout(); fig.savefig(OUT / f"map_{kind}{SUFFIX[traj]}.png", dpi=150, facecolor="white", bbox_inches="tight"); plt.show()
"""),
    ("code", "figure(\"sources\", \"lawn\")"),
    ("code", "figure(\"sources\", \"lawn100\")"),
    ("code", "figure(\"cells\", \"lawn\")"),
    ("code", "figure(\"cells\", \"lawn100\")"),
    ("code", "figure(\"smoothed\", \"lawn\")"),
    ("code", "figure(\"smoothed\", \"lawn100\")"),
    ("md", r"""
## 5. Plan and height
Test sources, `lawn20x20` and `lawn40x40`, one figure per height. Median horizontal (solid) and vertical (dashed) error
of the localized sources against the distance in plan from the nearest waypoint of the flight, in bins of `BIN` m (bins
with fewer than 20 sources are left out).
"""),
    ("code", when("any(k[2] == 'test' for k in M)", "no MUSIC4 on the test sources yet", r"""
BIN = 3.0
rows = []
for traj in TRAJ:
    panels = panels_of(traj)
    if not panels:
        print(f"{HEIGHT[traj]}: no MUSIC4 on the test sources of MAP_FLIGHTS yet")
        continue
    scenes = list(dict.fromkeys(p[0] for p in panels))
    fig, axes = plt.subplots(1, len(scenes), figsize=(5.4 * len(scenes), 4.2), squeeze=False, sharey=True)
    for ax, scene in zip(axes[0], scenes):
        for i, f in enumerate([p[1] for p in panels if p[0] == scene]):
            d = M[(scene, traj, "test", f)]
            W = LAY[(scene, traj)]["waypoints"][keep(scene, traj, f)]
            dist = np.linalg.norm(d["true"][:, None, :2] - W[None, :, :2], axis=2).min(1)
            ok = np.isfinite(d["e2d"])
            edges = np.arange(0, dist[ok].max() + BIN, BIN)
            mid, h, v = [], [], []
            for a, b in zip(edges[:-1], edges[1:]):
                m = ok & (dist >= a) & (dist < b)
                if m.sum() >= 20:
                    mid.append((a + b) / 2); h.append(np.median(d["e2d"][m])); v.append(np.median(d["ez"][m]))
                    rows.append(dict(scene=scene, height=HEIGHT[traj], flight=f, distance=f"{a:.0f}-{b:.0f} m", sources=int(m.sum()),
                                     median_2d=h[-1], median_vert=v[-1]))
            c = plt.get_cmap("tab10")(i)
            ax.plot(mid, h, "-o", c=c, ms=3, label=f"{f} plan")
            ax.plot(mid, v, "--s", c=c, ms=3, label=f"{f} height")
        ax.set(title=f"{scene}, {HEIGHT[traj]}", xlabel="distance in plan from the nearest waypoint [m]")
        ax.grid(True, alpha=0.3); ax.legend(loc="upper right", fontsize=7)
    axes[0, 0].set_ylabel("median error [m]")
    fig.suptitle(f"MUSIC4, flights at {HEIGHT[traj]}", x=0.01, ha="left")
    plt.tight_layout(); fig.savefig(OUT / f"plan_height{SUFFIX[traj]}.png", dpi=150, facecolor="white", bbox_inches="tight"); plt.show()
H = pd.DataFrame(rows)
H.to_csv(OUT / "plan_height.csv", index=False)
display(H.style.format({"median_2d": "{:.2f}", "median_vert": "{:.2f}"}).hide(axis="index"))
""")),
    ("md", r"""
## 6. Every flight on the cells map
The discrete map of section 4 (mean 3D error in cells of `CELL` m, empty cells filled, light blue: not localized) for
every flight that has MUSIC4 on the test sources: one figure per scene and height, the flights in the order of the table.
"""),
    ("code", when("any(k[2] == 'test' for k in M)", "no MUSIC4 on the test sources yet", r"""
for scene, traj_ in [(s, t) for s in SCENES for t in TRAJ]:
    keys = sorted([k for k in M if k[0] == scene and k[1] == traj_ and k[2] == "test"],
                  key=lambda k: ORDER.index(flight_name(k[1], k[3])) if flight_name(k[1], k[3]) in ORDER else 99)
    if not keys:
        continue
    ncol = min(4, len(keys)); nrow = int(np.ceil(len(keys) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(5.4 * ncol, 4.9 * nrow), squeeze=False)
    for a in axes.flat:
        a.set_axis_off()
    for a, (sc_, traj, s_, wp) in zip(axes.flat, keys):
        a.set_axis_on()
        d = M[(sc_, traj, s_, wp)]
        e, P = d["e"].values, d["true"]
        W = LAY[(scene, traj)]["waypoints"][keep(scene, traj, wp)]
        ok = np.isfinite(e)
        pc = cells(a, scene, P, e)
        frame(a, scene, P, W)
        err_colorbar(fig, a, pc, "mean 3D error [m]")
        a.set_title(f"{flight_name(traj, wp)}, {len(W)} wp, localized {ok.mean():.0%}, "
                    f"median {np.median(e[ok]) if ok.any() else np.nan:.2f} m", fontsize=10)
    fig.suptitle(f"MUSIC4, {scene}, flights at {HEIGHT[traj_]}: mean 3D error in cells of {CELL:g} x {CELL:g} m "
                 "(light blue: not localized; grey: buildings)", x=0.01, ha="left")
    plt.tight_layout(); fig.savefig(OUT / f"cells_{scene}_flights{SUFFIX[traj_]}.png", dpi=150, facecolor="white", bbox_inches="tight"); plt.show()
""")),
    ("md", r"""
## 7. Direction error against the angle from the vertical
Why a flight localizes differently at 100 m than at 20 m with the same nodes. Test sources, one figure per flight in
`FLIGHTS7`, the two heights side by side (the only place where they are drawn together, because it compares them). For
every usable link (estimated SNR above eta) the angle between the direction from MUSIC and the true direction from the
drone to the source, against the angle of the true direction from the vertical below the drone (0: the source right
under the drone; the array is horizontal, so 90 is along its plane).
- top: median direction error per bin of `ABIN` degrees (bins with fewer than 50 links left out), every usable link;
- bottom: where the 4 links used by MUSIC4 for each source (the strongest usable ones) fall, share per bin.

The table gives, for the links used by MUSIC4, the median angle from the vertical and the median direction error with
its 95% bootstrap interval (links of the same source are not independent, so the interval is optimistic).
"""),
    ("code", when("any(k[2] == 'test' for k in M)", "no MUSIC4 on the test sources yet", r"""
from src.music.steering import direction
from src.music.triangulate import MAX_WP
from src.charting.common.data import load_received
from src.receiver.make_received import out_path

ABIN = 5.0
FLIGHTS7 = ["lawn20x20", "lawn40x40"]


def link_angles(scene, traj, wp):
    # per usable link of the test sources: angle from the vertical, direction error, used by MUSIC4 or not
    f = MDIR / f"{scene}_{traj}_test{'' if wp == 'lawn20x20' else '_' + wp}.npz"
    if not f.exists() or not out_path(f"{scene}_{traj}", 1).exists():
        return None
    z, rec = np.load(f), load_received(f"{scene}_{traj}")
    ids, phi, th = z["ids"], z["phi"], z["theta"]
    ok = np.isfinite(phi)                                          # usable and switched on
    snr = np.where(ok, rec["snr"][ids], -np.inf)
    rank = np.argsort(np.argsort(-snr, axis=1), axis=1)
    used = ok & (rank < MAX_WP) & (ok.sum(1, keepdims=True) >= MAX_WP)
    s, w = np.nonzero(ok)
    v = z["true"][s] - rec["q"][w]
    u_true = v / np.linalg.norm(v, axis=1, keepdims=True)
    u_est = direction(np.deg2rad(phi[s, w]), np.deg2rad(th[s, w]))
    err = np.degrees(np.arccos(np.clip((u_true * u_est).sum(1), -1, 1)))
    nadir = np.degrees(np.arccos(np.clip(-u_true[:, 2], -1, 1)))
    return dict(err=err, nadir=nadir, used=used[s, w])


A = {(scene, traj, f): r for scene in SCENES for traj in TRAJ for f in FLIGHTS7
     if (scene, traj, "test", f) in M and (r := link_angles(scene, traj, f)) is not None}
edges = np.arange(0, 90 + ABIN, ABIN)
mid = (edges[:-1] + edges[1:]) / 2
rows = []
for f in FLIGHTS7:
    scenes = [sc for sc in SCENES if all((sc, t, f) in A for t in TRAJ)]
    if not scenes:
        print(f"{f}: no scene with MUSIC4 at both heights on the test sources yet")
        continue
    fig, axes = plt.subplots(2, len(scenes), figsize=(5.4 * len(scenes), 7.2), squeeze=False, sharex=True)
    for j, scene in enumerate(scenes):
        for i, traj in enumerate(TRAJ):
            r, name, h = A[(scene, traj, f)], f, HEIGHT[traj]
            b = np.digitize(r["nadir"], edges) - 1
            med = [np.median(r["err"][b == k]) if (b == k).sum() >= 50 else np.nan for k in range(len(mid))]
            c = plt.get_cmap("tab10")(i)
            axes[0, j].plot(mid, med, "-o", c=c, ms=3, label=f"{name} ({h})")
            u = r["used"]
            axes[1, j].step(mid, np.bincount(b[u], minlength=len(mid))[:len(mid)] / u.sum(), where="mid", c=c, label=f"{name} ({h})")
            lo, hi = bootstrap_median_ci(r["err"][u])
            rows.append(dict(scene=scene, flight=name, height=h, links_used=int(u.sum()),
                             angle_from_vertical=np.median(r["nadir"][u]), direction_error=np.median(r["err"][u]),
                             ci=f"[{lo:.2f}, {hi:.2f}]", direction_error_all=np.median(r["err"])))
        axes[0, j].set(title=f"{scene}, {f}", ylabel="median direction error [deg]")
        axes[1, j].set(xlabel="true direction, angle from the vertical [deg]", ylabel="share of the links used by MUSIC4")
        for a in axes[:, j]:
            a.grid(True, alpha=0.3); a.legend(fontsize=7)
    fig.suptitle(f"MUSIC4, {f} at 20 and at 100 m", x=0.01, ha="left")
    plt.tight_layout(); fig.savefig(OUT / f"angle_vertical_{f}.png", dpi=150, facecolor="white", bbox_inches="tight"); plt.show()
if rows:
    D = pd.DataFrame(rows)
    D.to_csv(OUT / "angle_vertical.csv", index=False)
    display(D.style.format({"angle_from_vertical": "{:.1f}", "direction_error": "{:.2f}", "direction_error_all": "{:.2f}"}).hide(axis="index"))
""")),
    ("md", r"""
## 8. Every flight at 20 m and at 100 m
Test sources. One panel per scene, one column per flight that has MUSIC4 at both heights: the median 3D error of the
localized sources at 20 m (blue) and at 100 m (orange) with their 95% bootstrap intervals, joined by a line. Below
the name of the flight the share of localized sources at 20 / 100 m. The table below gives the difference with its
significance: paired bootstrap of the median on the sources localized at both heights (the `vs 20 m` column of
section 1), **yes** where the interval does not contain 0.
"""),
    ("code", when("any(k[1] == 'lawn100' and k[2] == 'test' for k in M)", "no MUSIC4 at 100 m on the test sources yet", r"""
C20, C100 = "#1f77b4", "#ff7f0e"
rows = []
scenes = [sc for sc in SCENES if any((sc, "lawn", "test", f) in M and (sc, "lawn100", "test", f) in M for f in ORDER)]
if not scenes:
    print("no flight with MUSIC4 at both heights on the test sources yet")
else:
    fl = {sc: [f for f in ORDER if (sc, "lawn", "test", f) in M and (sc, "lawn100", "test", f) in M] for sc in scenes}
    fig, axes = plt.subplots(len(scenes), 1, figsize=(max(6, 1.25 * max(map(len, fl.values())) + 2), 4.2 * len(scenes)), squeeze=False)
    for ax, scene in zip(axes[:, 0], scenes):
        labels = []
        for i, f in enumerate(fl[scene]):
            e20, e100 = M[(scene, "lawn", "test", f)]["e"], M[(scene, "lawn100", "test", f)]["e"]
            pts = []
            for dx, e, c in [(-0.12, e20, C20), (0.12, e100, C100)]:
                loc = e.dropna()
                m = np.median(loc) if len(loc) else np.nan
                lo, hi = bootstrap_median_ci(loc.values) if len(loc) > 1 else (np.nan, np.nan)
                ax.errorbar(i + dx, m, yerr=[[m - lo], [hi - m]], fmt="o", c=c, ms=6, capsize=3, zorder=3)
                pts.append((i + dx, m, lo, hi, len(loc) / len(e)))
            ax.plot([pts[0][0], pts[1][0]], [pts[0][1], pts[1][1]], "-", c="0.6", lw=1, zorder=2)
            both = e20.dropna().index.intersection(e100.dropna().index)
            dm, (a, b) = paired_bootstrap(e100[both].values, e20[both].values) if len(both) > 1 else (np.nan, (np.nan, np.nan))
            sig = a > 0 or b < 0
            labels.append(f"{f}\n{pts[0][4]:.0%} / {pts[1][4]:.0%}")
            rows.append(dict(scene=scene, flight=f, median_20m=pts[0][1], ci_20m=f"[{pts[0][2]:.2f}, {pts[0][3]:.2f}]",
                             median_100m=pts[1][1], ci_100m=f"[{pts[1][2]:.2f}, {pts[1][3]:.2f}]",
                             localized_20m=pts[0][4], localized_100m=pts[1][4],
                             **{"100 m - 20 m [m]": f"{dm:+.2f} [{a:+.2f}, {b:+.2f}]", "significant": "yes" if sig else "no"}))
        ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, fontsize=8)
        ax.set(title=scene, ylabel="median 3D error [m]"); ax.set_ylim(bottom=0)
        ax.grid(True, axis="y", alpha=0.3)
        ax.plot([], [], "o", c=C20, label="20 m"); ax.plot([], [], "o", c=C100, label="100 m"); ax.legend(fontsize=8, loc="upper left")
    fig.suptitle("MUSIC4, every flight at 20 m and at 100 m (test; under the name: localized at 20 / 100 m)", x=0.01, ha="left")
    plt.tight_layout(); fig.savefig(OUT / "flights_20_100.png", dpi=150, facecolor="white", bbox_inches="tight"); plt.show()
    F = pd.DataFrame(rows)
    F.to_csv(OUT / "flights_20_100.csv", index=False)
    display(F.style.format({"median_20m": "{:.2f}", "median_100m": "{:.2f}", "localized_20m": "{:.1%}",
                            "localized_100m": "{:.1%}"}).hide(axis="index"))
""")),
    ("md", r"""
## 9. Ablation on the number of waypoints
At 20 m, the whole serpentine `lawn20x20`, then its levels `thin1`, `thin2`, ... (each one the previous halved on the
20 m grid, the waypoints spread evenly) and last the 4 `corners`. In plain and rural `thin2` is the same as `lawn40x40`.
**What it shows**: on the val and test sources, the share of localized sources and the median 3D error of the
localized ones against the number of waypoints (logarithmic axis), one curve per scene. The table gives the statistics
and, for every level, the difference of the median from the level before with its 95% interval (paired bootstrap on
the sources that both localize), **yes** where the interval does not contain 0.
"""),
    ("code", when("len(ABL)", "no MUSIC4 on the levels of the ablation yet (sbatch slurm/receiver.sh <scene>_lawn)", r"""
def plain_log(a):
    a.set_major_locator(LogLocator(subs=(1, 2, 5)))
    a.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    a.set_minor_formatter(NullFormatter())


def levels(scene):
    # the flights of the ablation of the scene at 20 m, from the most waypoints to the fewest, without repetitions
    q = LAY[(scene, "lawn")]["waypoints"]
    names = ["lawn20x20"] + sorted({k[3] for k in ABL if k[0] == scene}, key=lambda w: int(w[4:])) + ["corners"]
    out, seen = [], []
    for w in names:
        k = set(select(q, w, f"{scene}_lawn").tolist())
        if k not in seen:
            out.append((w, len(k))); seen.append(k)
    return out


ALL = {**M, **ABL}
rows = []
fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), sharex=True)
for j, s in enumerate(SETS):
    for scene in SCENES:
        if (scene, "lawn") not in LAY:
            continue
        lv = [(w, n) for w, n in levels(scene) if (scene, "lawn", s, w) in ALL]
        if not lv:
            continue
        x, med, loc_share, prev = [], [], [], None
        for w, n in lv:
            e = ALL[(scene, "lawn", s, w)]["e"]
            loc = e.dropna()
            r = dict(set=s, scene=scene, flight=w, W=n, localized=len(loc) / len(e), **loc_stats(loc.values))
            if prev is not None:
                both = loc.index.intersection(prev.dropna().index)
                if len(both) > 1:
                    dm, (a, b) = paired_bootstrap(e[both].values, prev[both].values)
                    r.update({"vs level before [m]": f"{dm:+.2f} [{a:+.2f}, {b:+.2f}]", "significant": "yes" if a > 0 or b < 0 else "no"})
            rows.append(r); prev = e
            x.append(n); med.append(r["median"]); loc_share.append(r["localized"])
        axes[0, j].plot(x, loc_share, "o-", label=scene); axes[1, j].plot(x, med, "o-", label=scene)
    axes[0, j].set(title=f"{s} sources", ylabel="localized sources"); axes[0, j].set_ylim(0, 1.02)
    axes[1, j].set(xlabel="waypoints", ylabel="median 3D error [m]", xscale="log"); axes[1, j].set_ylim(bottom=0)
    for ax in axes[:, j]:
        ax.grid(True, which="both", alpha=0.3); plain_log(ax.xaxis)
axes[0, 0].legend(fontsize=8)
fig.suptitle("MUSIC4, ablation on the number of waypoints at 20 m", x=0.01, ha="left")
plt.tight_layout(); fig.savefig(OUT / "ablation.png", dpi=150, facecolor="white", bbox_inches="tight"); plt.show()
A = pd.DataFrame(rows)
A.to_csv(OUT / "ablation.csv", index=False)
for s in SETS:
    t = A[A["set"] == s].drop(columns="set")
    if len(t):
        print(f"{s} sources")
        display(t.style.format({"localized": "{:.1%}", **{k: "{:.2f}" for k in STATS}}, na_rep="").hide(axis="index"))
""")),
]

nb = {"cells": [dict(cell_type="markdown" if k == "md" else "code", metadata={}, source=t.strip("\n"),
                     **({} if k == "md" else dict(outputs=[], execution_count=None))) for k, t in CELLS],
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
Path(__file__).resolve().parents[1].joinpath("03_music.ipynb").write_text(json.dumps(nb, indent=1))
print(f"03_music written, {len(CELLS)} cells")
