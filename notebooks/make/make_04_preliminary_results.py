"""
Builds notebooks/04_preliminary_results.ipynb (run from the repo root: python notebooks/make/make_04_preliminary_results.py).
Edit the cells here, not in the notebook: the notebook is rewritten every time. One figure per cell.
"""
import json
from pathlib import Path

CELLS = [
    ("md", r"""
# 04 Preliminary results
The results as they arrive, in two parts.

**Part V, validation.** The validation sources (10% of the sources of each scenario) are used for every design
choice: MUSIC4 as the reference, then the charting pipelines (csi, feat), their architectures and losses, Optuna.
**Part T, test.** The test sources (20%) only once, at the end, on the final models trained on train + val (80%).

Metrics of the 3D error per source: number of localised sources, median (with its 95% bootstrap interval), p90,
p95, RMSE, MAE, 2D and vertical median, CDF; chart quality of the charting runs: TW, CT, KS. Figures are saved in
`results/report/` (`results/report/<waypoints>/` for a waypoint subset). Everything missing is skipped.

**Waypoints** (`WP` in the next cell, `src/common/waypoints.py`): `"all"` the whole circle, `"half_right"` only
the waypoints on the right half of the circle, the others switched off (MUSIC4 `results/music/<scenario>_val_half_right.npz`,
charting runs `half_<architecture>_M_s0`). The switched off waypoints are not drawn and the trajectory is only the
kept arc.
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

from src.charting.common.data import load_received, los_matrix
from src.metrics.groups import LOS_KEYS, source_groups
from src.metrics.metrics import bootstrap_median_ci, cdf
from src.scene.contour import contour, draw as draw_contour
from src.scene.layout import CONFIG, split
from src.common.waypoints import select, subset_rec

WP = "half_right"                                  # "all" or "half_right"
PRE, MTAG = ("", "") if WP == "all" else ("half_", f"_{WP}")   # run prefix and MUSIC4 file tag of the subset

SCEN = ["plain_circle", "rural_circle", "urbansynth_circle"]   # urbandlr_circle when its geometry is final
COL = {"plain_circle": "#2a78d6", "rural_circle": "#d6452a", "urbandlr_circle": "#7b3fbf", "urbansynth_circle": "#2a9d8f"}
OUT = ROOT / "results" / "report" / ("" if WP == "all" else WP)
OUT.mkdir(parents=True, exist_ok=True)
pd.set_option("display.width", 200)


def summary(e3, e2=None, ez=None, total=None):
    e3 = np.asarray(e3)
    lo, hi = bootstrap_median_ci(e3)
    s = dict(localised=f"{len(e3)}" + (f" of {total}" if total else ""), median=np.median(e3), median_ci=f"[{lo:.2f}, {hi:.2f}]",
             p90=np.percentile(e3, 90), p95=np.percentile(e3, 95), rmse=np.sqrt(np.mean(e3 ** 2)), mae=e3.mean())
    if e2 is not None:
        s.update(median_2d=np.median(e2), median_vert=np.median(ez))
    return s


def plain_log(ax, axis="x"):
    a = ax.xaxis if axis == "x" else ax.yaxis
    a.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
    a.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    a.set_minor_formatter(NullFormatter())


def save(fig, name):
    fig.savefig(OUT / name, dpi=150, facecolor="white", bbox_inches="tight")


def draw_scene(ax, sc, rec, used=None):
    # contours of the scene (terrain, buildings, paved areas), the trajectory and its waypoints (used: the waypoints
    # used, a boolean mask; the others are drawn hollow); with a waypoint subset (WP) rec has only the kept
    # waypoints, so the switched off ones are not drawn and the trajectory is the kept arc, not closed
    draw_contour(ax, split(sc)[0])
    q = rec["q"]
    used = np.ones(len(q), bool) if used is None else np.asarray(used, bool)
    closed = rec.get("W_all", rec["W"]) == rec["W"]
    t = np.r_[q, q[:1]] if closed else q
    ax.plot(t[:, 0], t[:, 1], "-", color="k", lw=1, zorder=5)
    ax.scatter(q[used, 0], q[used, 1], s=24, marker="^", color="#1f77b4", edgecolors="k", linewidths=0.5, zorder=6,
               label="waypoints")
    if (~used).any():
        ax.scatter(q[~used, 0], q[~used, 1], s=24, marker="^", facecolors="none", edgecolors="0.4", linewidths=0.6,
                   zorder=6, label="waypoints not used")
    xy = np.r_[rec["pos"][:, :2], q[:, :2]]                    # the source area and the trajectory, 3 m margin
    lo, hi = xy.min(0) - 3, xy.max(0) + 3
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1])


def map_legend(fig, lost=False, unused=False):
    # one legend for the whole figure, under the panels: trajectory and waypoints (and the markers of the panels)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color="k", lw=1, label="trajectory"),
         Line2D([], [], color="#1f77b4", marker="^", ls="", mec="k", mew=0.5, label="waypoints")]
    if unused:
        h.append(Line2D([], [], color="0.4", marker="^", ls="", mfc="none", label="waypoints not used"))
    if lost:
        h.append(Line2D([], [], color="0.6", marker="x", ls="", label="source not localised"))
    fig.legend(handles=h, loc="upper center", ncol=len(h), fontsize=9, bbox_to_anchor=(0.5, 0.0), frameon=False)


LOG_ERR = dict(cmap="magma_r", vmin=np.log10(0.2), vmax=np.log10(20))
ERR_TICKS = [0.2, 0.5, 1, 2, 5, 10, 20]


def err_colorbar(fig, ax, mappable, label="3D error [m]"):
    cb = fig.colorbar(mappable, ax=ax, shrink=0.8, label=label)
    cb.set_ticks(np.log10(ERR_TICKS)); cb.set_ticklabels([f"{v:g}" for v in ERR_TICKS])


def heat(ax, sc, rec, err, cell=5.0, fill=False):
    # Mean 3D error of the validation sources in square cells of `cell` metres (the same size in every scenario).
    # Colour of a cell:
    #   error colour   mean 3D error of its localised sources
    #   light blue     it has sources, none localised
    #   white          it has no validation source
    # fill=True interpolates the white cells from the 8 cells around them:
    #   at least as many not localised neighbours as measured ones (and at least 1) -> light blue (not localised)
    #   otherwise, at least 1 measured neighbour          -> mean of the measured neighbours
    #   repeated with the newly estimated cells until no white cell changes (runs of 2, 3, ... empty cells are filled too)
    # Cells inside a building (centre in a building footprint, no source) are excluded a priori: never filled and
    # never counted as neighbours, so that the filling does not run through the buildings
    from matplotlib.colors import ListedColormap
    ev = rec["split"]["val"]
    xy = rec["pos"][ev, :2]
    x0, y0 = np.floor(xy.min(0) / cell) * cell
    ex = np.arange(x0, xy[:, 0].max() + cell, cell)
    ey = np.arange(y0, xy[:, 1].max() + cell, cell)
    nx, ny = len(ex) - 1, len(ey) - 1
    ix = np.clip(((xy[:, 0] - x0) // cell).astype(int), 0, nx - 1)
    iy = np.clip(((xy[:, 1] - y0) // cell).astype(int), 0, ny - 1)

    tot, cnt, n_all = np.zeros((nx, ny)), np.zeros((nx, ny)), np.zeros((nx, ny))
    for s, i, j in zip(ev, ix, iy):
        n_all[i, j] += 1
        if s in err:
            tot[i, j] += err[s]
            cnt[i, j] += 1
    M = np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan)            # measured cells: mean error
    lost = (n_all > 0) & (cnt == 0)                                     # cells with sources, none localised
    from shapely import contains_xy
    bld = contour(split(sc)[0])["buildings"]
    cx, cy = np.meshgrid(ex[:-1] + cell / 2, ey[:-1] + cell / 2, indexing="ij")
    inside = (contains_xy(bld, cx, cy) if bld is not None else np.zeros((nx, ny), bool)) & (n_all == 0)

    if fill:
        def neighbours(A, pad):                                         # the 8 cells around every cell, (8, nx, ny)
            P = np.pad(A, 1, constant_values=pad)
            return np.stack([P[1 + di:1 + di + nx, 1 + dj:1 + dj + ny]
                             for di in (-1, 0, 1) for dj in (-1, 0, 1) if di or dj])
        while True:                                                     # until no white cell can be filled any more
            nb_err = neighbours(M, np.nan)
            n_meas = np.isfinite(nb_err).sum(0)                         # measured (or already filled) neighbours
            n_lost = neighbours(lost, False).sum(0)                     # not localised neighbours
            empty = np.isnan(M) & ~lost & ~inside
            to_lost = empty & (n_lost >= n_meas) & (n_lost > 0)
            to_mean = empty & ~to_lost & (n_meas >= 1)
            if not (to_lost | to_mean).any():
                break
            M = np.where(to_mean, np.nansum(nb_err, 0) / np.maximum(n_meas, 1), M)
            lost = lost | to_lost

    ax.pcolormesh(ex, ey, np.where(lost, 1.0, np.nan).T, cmap=ListedColormap(["#9ecae1"]), zorder=1)
    pc = ax.pcolormesh(ex, ey, np.log10(M).T, zorder=2, **LOG_ERR)
    draw_scene(ax, sc, rec)
    ax.set(aspect="equal", xlabel="x [m]", ylabel="y [m]")
    return pc


def smooth(ax, sc, rec, err, sigma=5.0, step=1.0):
    # Gaussian kernel smoothing of the error: at every point of a 1 m grid, the mean 3D error of the localised
    # validation sources weighted by exp(-d^2 / (2 sigma^2)), d their distance from the point; coloured everywhere in
    # the source area except inside the buildings. Far from the sources (gaps, edges) the value is the mean of the
    # nearest ones: a smoothed estimate between the sources, not a measurement at every point
    from shapely import contains_xy
    ids = np.array([s for s in rec["split"]["val"] if s in err])
    xy, e = rec["pos"][ids, :2], np.array([err[s] for s in ids])
    gx = np.arange(xy[:, 0].min(), xy[:, 0].max() + step, step)
    gy = np.arange(xy[:, 1].min(), xy[:, 1].max() + step, step)
    GX, GY = np.meshgrid(gx, gy)
    G = np.c_[GX.ravel(), GY.ravel()]
    F = np.full(len(G), np.nan)
    for i in range(0, len(G), 4096):
        d2 = ((G[i:i + 4096, None, :] - xy[None]) ** 2).sum(-1)
        w = np.exp(-0.5 * (d2 - d2.min(1, keepdims=True)) / sigma ** 2)   # shifted: never all zero
        F[i:i + 4096] = (w * e).sum(1) / w.sum(1)
    b = contour(split(sc)[0])["buildings"]
    if b is not None:
        F[contains_xy(b, G[:, 0], G[:, 1])] = np.nan
    pc = ax.pcolormesh(gx, gy, np.log10(F.reshape(GX.shape)), shading="nearest", zorder=2, **LOG_ERR)
    draw_scene(ax, sc, rec)
    ax.set(aspect="equal", xlabel="x [m]", ylabel="y [m]")
    return pc

"""),
    ("md", r"""
# Part V: validation
"""),
    ("md", r"""
## V.0 Scenarios
A scenario is a scene plus a drone trajectory (`configs/scenarios.json`). The table gives what each scenario is
and how many of its links the receiver can use: a waypoint is usable for a source when the preamble is detected
and the SNR is above the threshold of the receiver. MUSIC4 needs at least 4 usable waypoints per source.
"""),
    ("code", r"""
REC, LOS, GRP, rows = {}, {}, {}, []
for sc in SCEN:
    try:
        rec = load_received(sc)
        los = los_matrix(sc, rec["S"], rec["W"])
    except FileNotFoundError as ex:
        print(f"{sc}: {ex.filename} missing, skipped")
        continue
    keep = select(rec["q"], WP)                     # waypoints switched on (all, or a subset)
    rec, los = subset_rec(rec, keep), los[:, keep]
    REC[sc], LOS[sc] = rec, los
    GRP[sc] = source_groups(sc, "val", rec=rec, los=los)
    scene, traj = split(sc)
    t = CONFIG["trajectories"][traj]
    q = rec["q"]
    radius = np.linalg.norm(q[:, :2] - q[:, :2].mean(0), axis=1).mean()
    m, ev = rec["mask"], rec["split"]["val"]
    shape = f"circle, radius {radius:.0f} m" if t["kind"] == "circle" else f"lawnmower, lines every {t['line']:g} m"
    rows.append({"scenario": sc, "scene": CONFIG["scenes"][scene]["what"],
                 "trajectory": f"{shape}, {t['alt']:g} m above the ground, one waypoint every {t['wp']:g} m",
                 "sources": rec["S"], "waypoints": f"{rec['W']} of {rec['W_all']}", "val sources": len(ev),
                 "usable links [%]": 100 * m.mean(), "LoS among usable [%]": 100 * LOS[sc][m].mean(),
                 "val with >= 4 usable [%]": 100 * (m[ev].sum(1) >= 4).mean()})
pd.DataFrame(rows).set_index("scenario").round(1) if rows else "no received file yet"
"""),
    ("code", r"""
if REC:
    fig, axes = plt.subplots(1, len(REC), figsize=(5.2 * len(REC), 4.8), squeeze=False)
    for ax, (sc, rec) in zip(axes[0], REC.items()):
        ev = rec["split"]["val"]
        n = rec["mask"][ev].sum(1)
        p = ax.scatter(rec["pos"][ev, 0], rec["pos"][ev, 1], c=n, s=6, cmap="viridis", vmin=0, vmax=rec["W"], zorder=3)
        draw_scene(ax, sc, rec)
        ax.set(aspect="equal", xlabel="x [m]", ylabel="y [m]", title=sc)
        plt.colorbar(p, ax=ax, shrink=0.8, label="usable waypoints")
    fig.suptitle("Validation sources, coloured by their number of usable waypoints (grey: buildings)", x=0.01, ha="left")
    plt.tight_layout(); map_legend(fig); save(fig, "v0_scenarios.png"); plt.show()
"""),
    ("md", r"""
## V.1 MUSIC4 on the validation sources
MUSIC4 (`results/music/<scenario>_val.npz`): the 4 strongest usable waypoints of each source, angles of arrival,
then the position. Sources with fewer than 4 usable waypoints are not localised.
"""),
    ("code", r"""
MUSIC, rows = {}, []
for sc in SCEN:
    f = ROOT / "results" / "music" / f"{sc}_val{MTAG}.npz"
    if not f.exists():
        print(f"{sc}: MUSIC4 on val not there yet (python -m src.music.run {sc} --set val --waypoints {WP}), skipped")
        continue
    z = np.load(f)
    ok = np.isfinite(z["est"]).all(1)
    d = z["est"][ok] - z["true"][ok]
    MUSIC[sc] = dict(ids=z["ids"][ok], e3=np.linalg.norm(d, axis=1), e2=np.linalg.norm(d[:, :2], axis=1),
                     ez=np.abs(d[:, 2]), ezs=d[:, 2], total=len(ok))
    m = MUSIC[sc]
    rows.append(dict(scenario=sc, **summary(m["e3"], m["e2"], m["ez"], m["total"]), median_vert_signed=np.median(m["ezs"])))
pd.DataFrame(rows).set_index("scenario").round(2) if rows else "no MUSIC4 result yet"
"""),
    ("code", r"""
if MUSIC:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.4), sharey=True)
    for k, ax, lab in (("e3", axes[0], "3D"), ("e2", axes[1], "2D (horizontal)"), ("ez", axes[2], "vertical")):
        for sc, m in MUSIC.items():
            x, p = cdf(m[k])
            ax.plot(x, p, lw=2, color=COL[sc], label=f"{sc}: median {np.median(x):.2f} m")
        ax.set(xscale="log", xlabel=f"{lab} error [m]", title=f"MUSIC4, {lab} error"); plain_log(ax)
        ax.grid(True, which="both", alpha=0.3); ax.legend(fontsize=8, loc="lower right")
    axes[0].set_ylabel("empirical CDF (localised sources)")
    plt.tight_layout(); save(fig, "v1_music_cdf.png"); plt.show()
"""),
    ("md", r"""
### V.1.1 MUSIC4 and NLoS
Each validation source is put in a group by how many of its 4 strongest usable waypoints (the ones MUSIC4 uses)
have a direct path ("<4": fewer than 4 usable waypoints, MUSIC4 cannot localise it), and by its number of usable
waypoints (`src/metrics/groups.py`). The tables give, per group, the sources, how many MUSIC4 localises and its
median and p90 3D error.
"""),
    ("code", r"""
def group_table(sc, key, keys):
    g, m = GRP[sc], MUSIC[sc]
    e = dict(zip(m["ids"].tolist(), m["e3"]))
    rows = []
    for k in keys:
        ss = g["ids"][g[key] == k]
        v = np.array([e[s] for s in ss if s in e])
        rows.append({"group": k, "sources": len(ss), "share [%]": 100 * len(ss) / len(g["ids"]), "localised": len(v),
                     "median": np.median(v) if len(v) else np.nan, "p90": np.percentile(v, 90) if len(v) else np.nan})
    return pd.DataFrame(rows).set_index("group").round(2)


for sc in SCEN:
    if sc in GRP and sc in MUSIC:
        print(f"\n{sc}: LoS links among the 4 strongest usable waypoints")
        display(group_table(sc, "los4", LOS_KEYS))
        print(f"{sc}: usable waypoints")
        display(group_table(sc, "usable_bin", GRP[sc]["bin_keys"]))
"""),
    ("code", r"""
have = [sc for sc in SCEN if sc in GRP and sc in MUSIC]
if have:
    fig, axes = plt.subplots(2, len(have), figsize=(5.2 * len(have), 7.6), squeeze=False)
    for j, sc in enumerate(have):
        for i, (key, keys, lab) in enumerate((("los4", LOS_KEYS, "LoS links among the 4 strongest"),
                                              ("usable_bin", GRP[sc]["bin_keys"], "usable waypoints"))):
            g, m = GRP[sc], MUSIC[sc]
            e = dict(zip(m["ids"].tolist(), m["e3"]))
            data = [np.array([e[s] for s in g["ids"][g[key] == k] if s in e]) for k in keys]
            n = [int((g[key] == k).sum()) for k in keys]
            ax = axes[i, j]
            pos = [x for x, d in enumerate(data) if len(d)]
            ax.boxplot([data[x] for x in pos], positions=pos, widths=0.6, whis=(5, 95), showfliers=False, patch_artist=True,
                       boxprops=dict(facecolor=COL[sc], alpha=0.6), medianprops=dict(color="k", lw=1.5))
            ax.set_xticks(range(len(keys)))
            ax.set_xticklabels([f"{k}\n{len(d)}/{c}" for k, d, c in zip(keys, data, n)], fontsize=8)
            ax.set(yscale="log", ylim=(0.1, 50), xlim=(-0.6, len(keys) - 0.4), xlabel=lab, ylabel="3D error [m]", title=sc)
            plain_log(ax, "y"); ax.grid(True, axis="y", which="major", alpha=0.3)
    fig.suptitle("MUSIC4 3D error per group (box: quartiles and median, whiskers: 5 to 95%; below the group: localised / sources)", x=0.01, ha="left")
    plt.tight_layout(); save(fig, "v1_music_groups.png"); plt.show()
"""),
    ("code", r"""
if have:
    fig, axes = plt.subplots(1, len(have), figsize=(5.2 * len(have), 4.8), squeeze=False)
    for ax, sc in zip(axes[0], have):
        rec, m = REC[sc], MUSIC[sc]
        ev = rec["split"]["val"]
        lost = np.setdiff1d(ev, m["ids"])
        p = ax.scatter(rec["pos"][m["ids"], 0], rec["pos"][m["ids"], 1], c=np.log10(m["e3"]), s=6, cmap="magma_r", zorder=3,
                       vmin=np.log10(0.2), vmax=np.log10(20))
        ax.scatter(rec["pos"][lost, 0], rec["pos"][lost, 1], marker="x", s=10, color="0.6", zorder=3)
        draw_scene(ax, sc, rec)
        cb = plt.colorbar(p, ax=ax, shrink=0.8, label="3D error [m]")
        cb.set_ticks(np.log10([0.2, 0.5, 1, 2, 5, 10, 20])); cb.set_ticklabels(["0.2", "0.5", "1", "2", "5", "10", "20"])
        ax.set(aspect="equal", xlabel="x [m]", ylabel="y [m]", title=f"{sc}: {len(lost)} not localised")
    fig.suptitle("MUSIC4 3D error of every validation source (grey: buildings)", x=0.01, ha="left")
    plt.tight_layout(); map_legend(fig, lost=True); save(fig, "v1_music_map.png"); plt.show()
"""),
    ("code", r"""
if have:
    fig, axes = plt.subplots(1, len(have), figsize=(5.2 * len(have), 4.8), squeeze=False)
    for ax, sc in zip(axes[0], have):
        e = dict(zip(MUSIC[sc]["ids"].tolist(), MUSIC[sc]["e3"]))
        pc = heat(ax, sc, REC[sc], e)
        err_colorbar(fig, ax, pc, "mean 3D error in the cell [m]")
        ax.set_title(f"{sc}: median {np.median(MUSIC[sc]['e3']):.2f} m")
    fig.suptitle("MUSIC4: mean 3D error in cells of 5 x 5 m (grey: buildings, light blue: sources not localised, white: no source)",
                 x=0.01, ha="left")
    plt.tight_layout(); map_legend(fig); save(fig, "v1_music_heatmap.png"); plt.show()
"""),
    ("code", r"""
if have:
    fig, axes = plt.subplots(1, len(have), figsize=(5.2 * len(have), 4.8), squeeze=False)
    for ax, sc in zip(axes[0], have):
        e = dict(zip(MUSIC[sc]["ids"].tolist(), MUSIC[sc]["e3"]))
        pc = heat(ax, sc, REC[sc], e, fill=True)
        err_colorbar(fig, ax, pc, "mean 3D error in the cell [m]")
        ax.set_title(f"{sc}: median {np.median(MUSIC[sc]['e3']):.2f} m")
    fig.suptitle("MUSIC4: mean 3D error in cells of 5 x 5 m, empty cells interpolated from the neighbouring cells "
                 "(grey: buildings, light blue: not localised)", x=0.01, ha="left")
    plt.tight_layout(); map_legend(fig); save(fig, "v1_music_heatmap_filled.png"); plt.show()
"""),
    ("code", r"""
if have:
    fig, axes = plt.subplots(1, len(have), figsize=(5.2 * len(have), 4.8), squeeze=False)
    for ax, sc in zip(axes[0], have):
        e = dict(zip(MUSIC[sc]["ids"].tolist(), MUSIC[sc]["e3"]))
        pc = smooth(ax, sc, REC[sc], e)
        err_colorbar(fig, ax, pc, "smoothed mean 3D error [m]")
        ax.set_title(f"{sc}: median {np.median(MUSIC[sc]['e3']):.2f} m")
    fig.suptitle("MUSIC4: Gaussian kernel smoothing of the 3D error (sigma 5 m; grey: buildings)", x=0.01, ha="left")
    plt.tight_layout(); map_legend(fig); save(fig, "v1_music_smooth.png"); plt.show()
"""),
    ("md", r"""
## V.2 csi pipeline (whole CSI)
Screening in size M: the architectures in `ARCH` (row encoder + head, `src/charting/csi/models.py`; whole circle: 9, half_right: the array encoder with the heads mlp, gru, lstm, tf) with the loss tri and,
when they arrive, with tri_mv (runs `mv_<architecture>_M_s0`). Same validation sources as MUSIC4. Errors per
source averaged over the 3 draws of the known sources; median with its 95% bootstrap interval; `vs_music` is the
paired bootstrap of the median against MUSIC4 on the sources both localise, `vs_best` the same against the best
architecture overall (lowest mean rank of the median over the scenarios, the same in every scenario; `tie_best`:
not significantly worse than it, a candidate finalist).
"""),
    ("code", r"""
from src.charting.common.evaluate import load_run
from src.metrics.metrics import paired_bootstrap
ARCH = (["mlp_mlp", "linear_tf", "cnn_mlp", "cnn_cnn", "cnn_tf", "cnn_gru", "array_mlp", "array_gru", "array_tf"]
        if WP == "all" else ["array_mlp", "array_gru", "array_lstm", "array_tf"])
LOSSES = {"tri": "", "tri_mv": "mv_"}
ACOL = dict(zip(ARCH, plt.cm.tab10(np.arange(len(ARCH)))))


def vs_music(e, sc):
    if sc not in MUSIC:
        return "", np.nan
    mu = dict(zip(MUSIC[sc]["ids"].tolist(), MUSIC[sc]["e3"]))
    cm = [s for s in e if s in mu]
    d, ci = paired_bootstrap([e[s] for s in cm], [mu[s] for s in cm])
    v = "better" if ci[1] < 0 else "worse" if ci[0] > 0 else "n.s."
    return f"{d:+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}] {v}", d


def screening(p, size="M"):
    # every run of pipeline p in the given size that exists: table rows and per source errors
    rows, ERR = [], {}
    for sc in SCEN:
        for loss, pre in LOSSES.items():
            for a in ARCH:
                d = ROOT / "results" / "charting" / sc / p / f"{PRE}{pre}{a}_{size}_s0"
                if not (d / "errors.npz").exists():
                    continue
                e3, e2, ez = load_run(sc, f"{p}/{d.name}")
                m = json.loads((d / "metrics.json").read_text())
                v = np.array(list(e3.values()))
                lo, hi = bootstrap_median_ci(v)
                txt, diff = vs_music(e3, sc)
                ERR[(sc, a, loss)] = e3
                rows.append(dict(scenario=sc, architecture=a, loss=loss, n=len(v), median=np.median(v), ci_lo=lo, ci_hi=hi,
                                 p90=np.percentile(v, 90), p95=np.percentile(v, 95), rmse=np.sqrt(np.mean(v ** 2)), mae=v.mean(),
                                 median_2d=np.median(list(e2.values())), median_vert=np.median(list(ez.values())),
                                 tw=m["tw"], ct=m["ct"], ks=m["ks"], params_M=m["params"] / 1e6, minutes=m["train_s"] / 60,
                                 vs_music=txt))
    T = pd.DataFrame(rows)
    T["vs_best"], T["tie_best"] = "", False
    BEST = {}
    for loss, t in (T.groupby("loss") if len(T) else []):
        r = t.assign(r=t.groupby("scenario")["median"].rank()).groupby("architecture")["r"].agg(["mean", "count"])
        BEST[loss] = r[r["count"] == r["count"].max()]["mean"].idxmin()
    for (sc, loss), t in (T.groupby(["scenario", "loss"]) if len(T) else []):
        best = BEST[loss]
        if (sc, best, loss) not in ERR:
            continue
        eb = ERR[(sc, best, loss)]
        for i, r in t.iterrows():
            if r["architecture"] == best:
                T.loc[i, ["vs_best", "tie_best"]] = ["best", True]
                continue
            e = ERR[(sc, r["architecture"], loss)]
            cm = [s for s in e if s in eb]
            d, ci = paired_bootstrap([e[s] for s in cm], [eb[s] for s in cm])
            tie = ci[0] <= 0
            T.loc[i, ["vs_best", "tie_best"]] = [f"{d:+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}] " + ("better" if ci[1] < 0 else "n.s." if tie else "worse"), tie]
    return T, ERR


def best_summary(T, p):
    # ranking of the architectures over the scenarios (rank of the median in every scenario, mean rank) for each loss,
    # the best overall and, per scenario, the ones not significantly worse than it; saved in
    # results/report/best_overall.json (one entry per pipeline and loss, updated every time the notebook runs)
    if not len(T):
        return
    f = OUT / "best_overall.json"
    J = json.loads(f.read_text()) if f.exists() else {}
    for loss, t in T.groupby("loss"):
        R = t.assign(rank=t.groupby("scenario")["median"].rank()).pivot(index="architecture", columns="scenario", values="rank")
        R["scenarios"] = R.notna().sum(1)
        R["mean rank"] = R.drop(columns="scenarios").mean(1)
        R = R.sort_values(["scenarios", "mean rank"], ascending=[False, True])
        best = R.index[0]
        ties = {sc: t[(t["scenario"] == sc) & t["tie_best"]]["architecture"].tolist() for sc in t["scenario"].unique()}
        complete = bool(R["scenarios"].max() == len([sc for sc in SCEN if sc in REC]) and len(R) == len(ARCH))
        print(f"\n{p} {loss}: best overall {best} (mean rank {R.loc[best, 'mean rank']:.1f} over {int(R.loc[best, 'scenarios'])} scenarios)"
              + ("" if complete else "  -- screening not complete yet, may change"))
        display(R.round(1))
        J[f"{p}_{loss}"] = dict(best=best, mean_rank=float(R.loc[best, "mean rank"]), complete=complete,
                                ranking=[dict(architecture=a, mean_rank=float(r["mean rank"]), scenarios=int(r["scenarios"]))
                                         for a, r in R.iterrows()],
                                not_worse_than_best=ties,
                                median={sc: float(t[(t["scenario"] == sc) & (t["architecture"] == best)]["median"].iloc[0])
                                        for sc in t["scenario"].unique() if best in set(t[t["scenario"] == sc]["architecture"])})
    f.write_text(json.dumps(J, indent=1))
    print(f"saved -> {f}")


def show_table(T):
    if not len(T):
        print("no run yet"); return
    for sc, t in T.groupby("scenario", sort=False):
        print(f"\n{sc}" + (f"   (MUSIC4: median {np.median(MUSIC[sc]['e3']):.2f} m, p90 {np.percentile(MUSIC[sc]['e3'], 90):.2f} m)" if sc in MUSIC else ""))
        display(t.drop(columns="scenario").sort_values("median").set_index(["architecture", "loss"]).round(2))
"""),
    ("code", r"""
CSI, CSI_ERR = screening("csi")
"""),
    ("code", r"""
show_table(CSI)
"""),
    ("code", r"""
best_summary(CSI, "csi")
"""),
    ("code", r"""
VCOL = {"better": "#2e8b57", "n.s.": "#8c8c8c", "worse": "#c0392b"}


def fig_medians(T, p, loss="tri"):
    # per scenario one panel, rows sorted by median: light bar p90, dark bar median with its 95% interval,
    # colour of the dark bar = paired bootstrap against MUSIC4 (green better, grey n.s., red worse); MUSIC4 hatched
    T = T[T["loss"] == loss]
    scs = [sc for sc in SCEN if sc in set(T["scenario"])]
    if not scs:
        return
    fig, axes = plt.subplots(1, len(scs), figsize=(5.4 * len(scs), 0.5 * (len(ARCH) + 1) + 1.6), squeeze=False)
    for ax, sc in zip(axes[0], scs):
        t = T[T["scenario"] == sc]
        R = [dict(name=r["architecture"], med=r["median"], lo=r["ci_lo"], hi=r["ci_hi"], p90=r["p90"],
                  v=r["vs_music"].split()[-1] if r["vs_music"] else "n.s.") for _, r in t.iterrows()]
        if sc in MUSIC:
            e = MUSIC[sc]["e3"]; lo, hi = bootstrap_median_ci(e)
            R.append(dict(name="MUSIC4", med=np.median(e), lo=lo, hi=hi, p90=np.percentile(e, 90), v="ref"))
        R = sorted(R, key=lambda r: r["med"], reverse=True)
        for y, r in enumerate(R):
            ref = r["v"] == "ref"
            c = "#4a4a4a" if ref else VCOL[r["v"]]
            ax.barh(y, r["p90"], height=0.7, color=c, alpha=0.22, hatch="//" if ref else None, edgecolor=c if ref else None)
            ax.barh(y, r["med"], height=0.38, color=c, hatch="//" if ref else None, edgecolor="white" if ref else None)
            ax.errorbar(r["med"], y, xerr=[[r["med"] - r["lo"]], [r["hi"] - r["med"]]], color="k", lw=1, capsize=2)
            ax.text(r["p90"], y, f"  {r['med']:.2f} | {r['p90']:.2f}", va="center", fontsize=8)
        tie = dict(zip(t["architecture"], t["tie_best"]))
        ax.set_yticks(range(len(R)))
        ax.set_yticklabels([r["name"] + ("  =" if tie.get(r["name"]) else "") for r in R])
        for lab in ax.get_yticklabels():
            if lab.get_text() == "MUSIC4":
                lab.set_fontweight("bold")
        ax.set(xlim=(0, max(r["p90"] for r in R) * 1.35), xlabel="3D error [m]", title=sc)
        ax.grid(True, axis="x", alpha=0.3)
    from matplotlib.patches import Patch
    h = [Patch(color=VCOL["better"], label="median, better than MUSIC4 (significant)"),
         Patch(color=VCOL["n.s."], label="median, not significantly different"),
         Patch(color=VCOL["worse"], label="median, worse than MUSIC4 (significant)"),
         Patch(facecolor="#4a4a4a", hatch="//", edgecolor="white", label="MUSIC4"),
         Patch(color="#8c8c8c", alpha=0.22, label="light bar: p90")]
    fig.legend(handles=h, loc="lower center", ncol=5, fontsize=8, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle(f"{p} pipeline, size M, loss {loss}, validation sources: median (with 95% interval) and p90, "
                 "numbers = median | p90 [m]; '=' after the name: best overall or not significantly worse than it", x=0.01, ha="left")
    plt.tight_layout(rect=(0, 0.05, 1, 1)); save(fig, f"v_{p}_medians_{loss}.png"); plt.show()


def fig_groups(T, ERR, p, loss="tri"):
    # NLoS study: median 3D error per group of sources (LoS links among the 4 strongest usable waypoints, the ones
    # MUSIC4 uses) for MUSIC4 and the best architecture overall (lowest mean rank of the median over the scenarios,
    # the same architecture in every panel). Filled marker: the model is
    # significantly better than MUSIC4 in that group; open: not better (worse, n.s. or fewer than 15 sources)
    T = T[T["loss"] == loss]
    scs = [sc for sc in SCEN if sc in set(T["scenario"]) and sc in GRP and sc in MUSIC]
    if not scs:
        return
    rank = T[T["scenario"].isin(scs)].assign(r=lambda d: d.groupby("scenario")["median"].rank())
    rank = rank.groupby("architecture")["r"].agg(["mean", "count"])
    best = [rank[rank["count"] == rank["count"].max()]["mean"].idxmin()]
    fig, axes = plt.subplots(1, len(scs), figsize=(5.4 * len(scs), 4.4), squeeze=False)
    for ax, sc in zip(axes[0], scs):
        g = GRP[sc]
        mu = dict(zip(MUSIC[sc]["ids"].tolist(), MUSIC[sc]["e3"]))
        keys = LOS_KEYS
        x = np.arange(len(keys))
        members = [g["ids"][g["los4"] == k].tolist() for k in keys]
        med = [np.median([mu[s] for s in ss if s in mu]) if any(s in mu for s in ss) else np.nan for ss in members]
        ax.plot(x, med, "-", color="k", lw=2, marker="o", ms=7, label="MUSIC4", zorder=3)
        for k_, a in enumerate(best):
            if (sc, a, loss) not in ERR:
                continue
            e = ERR[(sc, a, loss)]
            dx = 0.08 * (k_ - (len(best) - 1) / 2)
            for xi, ss in zip(x, members):
                v = [e[s] for s in ss if s in e]
                if not v:
                    continue
                cm = [s for s in ss if s in e and s in mu]
                better = False
                if len(cm) >= 15:
                    _, ci = paired_bootstrap([e[s] for s in cm], [mu[s] for s in cm])
                    better = ci[1] < 0
                ax.scatter(xi + dx, np.median(v), marker="o", s=55, facecolors=ACOL[a] if better else "none",
                           edgecolors=ACOL[a], linewidths=1.5, zorder=4)
            ax.plot(x + dx, [np.median([e[s] for s in ss if s in e]) if any(s in e for s in ss) else np.nan for ss in members],
                    "-", color=ACOL[a], lw=1, alpha=0.7, label=f"{p} {a}")
        ax.set_xticks(x); ax.set_xticklabels([f"{k}\n{len(ss)}" for k, ss in zip(keys, members)], fontsize=8)
        ax.set(yscale="log", ylim=(0.2, 50), xlabel="LoS links among the 4 strongest (and number of sources)",
               ylabel="median 3D error [m]", title=sc)
        plain_log(ax, "y"); ax.grid(True, axis="y", which="major", alpha=0.3)
        ax.legend(fontsize=8, loc="upper left")
    fig.suptitle(f"{p} pipeline, loss {loss}: median per LoS group, MUSIC4 against the best {p} architecture overall ({best[0]}, lowest mean rank) "
                 "(filled: significantly better than MUSIC4 in that group)", x=0.01, ha="left")
    plt.tight_layout(); save(fig, f"v_{p}_groups_{loss}.png"); plt.show()


def fig_map(T, ERR, p, loss="tri"):
    # 3D error of every validation source for the best architecture overall (lowest mean rank of the median), drawn
    # only when every architecture has finished in every scenario; same colour scale as the MUSIC4 map
    T = T[T["loss"] == loss]
    scs = [sc for sc in SCEN if sc in REC]
    missing = [(sc, a) for sc in scs for a in ARCH if (sc, a, loss) not in ERR]
    if not scs or missing:
        print(f"{p} {loss}: map of the best architecture when the screening is complete ({len(missing)} runs missing)")
        return
    r = T[T["scenario"].isin(scs)].assign(r=lambda d: d.groupby("scenario")["median"].rank())
    best = r.groupby("architecture")["r"].mean().idxmin()
    fig, axes = plt.subplots(1, len(scs), figsize=(5.2 * len(scs), 4.8), squeeze=False)
    for ax, sc in zip(axes[0], scs):
        rec, e = REC[sc], ERR[(sc, best, loss)]
        ids = np.array(list(e)); v = np.array(list(e.values()))
        lost = np.setdiff1d(rec["split"]["val"], ids)
        pc = ax.scatter(rec["pos"][ids, 0], rec["pos"][ids, 1], c=np.log10(v), s=6, cmap="magma_r", zorder=3,
                        vmin=np.log10(0.2), vmax=np.log10(20))
        ax.scatter(rec["pos"][lost, 0], rec["pos"][lost, 1], marker="x", s=10, color="0.6", zorder=3)
        draw_scene(ax, sc, rec)
        cb = plt.colorbar(pc, ax=ax, shrink=0.8, label="3D error [m]")
        cb.set_ticks(np.log10([0.2, 0.5, 1, 2, 5, 10, 20])); cb.set_ticklabels(["0.2", "0.5", "1", "2", "5", "10", "20"])
        ax.set(aspect="equal", xlabel="x [m]", ylabel="y [m]", title=f"{sc}: median {np.median(v):.2f} m, {len(lost)} not localised")
    fig.suptitle(f"{p} {best} (best {p} architecture overall), loss {loss}: 3D error of every validation source (grey: buildings)", x=0.01, ha="left")
    plt.tight_layout(); map_legend(fig, lost=True); save(fig, f"v_{p}_map_{loss}.png"); plt.show()


def fig_gauss(T, ERR, p, loss="tri"):
    # Gaussian kernel smoothing of the error (smooth) for the best architecture overall, when the screening is complete
    T = T[T["loss"] == loss]
    scs = [sc for sc in SCEN if sc in REC]
    missing = [(sc, a) for sc in scs for a in ARCH if (sc, a, loss) not in ERR]
    if not scs or missing:
        print(f"{p} {loss}: Gaussian map of the best architecture when the screening is complete ({len(missing)} runs missing)")
        return
    r = T[T["scenario"].isin(scs)].assign(r=lambda d: d.groupby("scenario")["median"].rank())
    best = r.groupby("architecture")["r"].mean().idxmin()
    fig, axes = plt.subplots(1, len(scs), figsize=(5.2 * len(scs), 4.8), squeeze=False)
    for ax, sc in zip(axes[0], scs):
        e = ERR[(sc, best, loss)]
        pc = smooth(ax, sc, REC[sc], e)
        err_colorbar(fig, ax, pc, "smoothed mean 3D error [m]")
        ax.set_title(f"{sc}: median {np.median(list(e.values())):.2f} m")
    fig.suptitle(f"{p} {best} (best {p} architecture overall), loss {loss}: Gaussian kernel smoothing of the 3D error "
                 "(sigma 5 m; grey: buildings)", x=0.01, ha="left")
    plt.tight_layout(); map_legend(fig); save(fig, f"v_{p}_smooth_{loss}.png"); plt.show()


def fig_smooth(T, ERR, p, loss="tri"):
    # heatmap with the empty cells filled (heat, fill=True) for the best architecture overall, when the screening is complete
    T = T[T["loss"] == loss]
    scs = [sc for sc in SCEN if sc in REC]
    missing = [(sc, a) for sc in scs for a in ARCH if (sc, a, loss) not in ERR]
    if not scs or missing:
        print(f"{p} {loss}: filled heatmap of the best architecture when the screening is complete ({len(missing)} runs missing)")
        return
    r = T[T["scenario"].isin(scs)].assign(r=lambda d: d.groupby("scenario")["median"].rank())
    best = r.groupby("architecture")["r"].mean().idxmin()
    fig, axes = plt.subplots(1, len(scs), figsize=(5.2 * len(scs), 4.8), squeeze=False)
    for ax, sc in zip(axes[0], scs):
        e = ERR[(sc, best, loss)]
        pc = heat(ax, sc, REC[sc], e, fill=True)
        err_colorbar(fig, ax, pc, "mean 3D error in the cell [m]")
        ax.set_title(f"{sc}: median {np.median(list(e.values())):.2f} m")
    fig.suptitle(f"{p} {best} (best {p} architecture overall), loss {loss}: mean 3D error in cells of 5 x 5 m, empty cells "
                 "interpolated from the neighbouring cells (grey: buildings, light blue: not localised)",
                 x=0.01, ha="left")
    plt.tight_layout(); map_legend(fig); save(fig, f"v_{p}_heatmap_filled_{loss}.png"); plt.show()


def fig_heat(T, ERR, p, loss="tri"):
    # mean 3D error in cells of 5 x 5 m for the best architecture overall, drawn when the screening is complete
    T = T[T["loss"] == loss]
    scs = [sc for sc in SCEN if sc in REC]
    missing = [(sc, a) for sc in scs for a in ARCH if (sc, a, loss) not in ERR]
    if not scs or missing:
        print(f"{p} {loss}: heatmap of the best architecture when the screening is complete ({len(missing)} runs missing)")
        return
    r = T[T["scenario"].isin(scs)].assign(r=lambda d: d.groupby("scenario")["median"].rank())
    best = r.groupby("architecture")["r"].mean().idxmin()
    fig, axes = plt.subplots(1, len(scs), figsize=(5.2 * len(scs), 4.8), squeeze=False)
    for ax, sc in zip(axes[0], scs):
        e = ERR[(sc, best, loss)]
        pc = heat(ax, sc, REC[sc], e)
        err_colorbar(fig, ax, pc, "mean 3D error in the cell [m]")
        ax.set_title(f"{sc}: median {np.median(list(e.values())):.2f} m")
    fig.suptitle(f"{p} {best} (best {p} architecture overall), loss {loss}: mean 3D error in cells of 5 x 5 m "
                 "(grey: buildings, light blue: sources not localised, white: no source)", x=0.01, ha="left")
    plt.tight_layout(); map_legend(fig); save(fig, f"v_{p}_heatmap_{loss}.png"); plt.show()


def fig_cdfs(ERR, p, loss="tri"):
    scs = [sc for sc in SCEN if any(k[0] == sc and k[2] == loss for k in ERR)]
    if not scs:
        return
    fig, axes = plt.subplots(1, len(scs), figsize=(5.4 * len(scs), 4.4), sharey=True, squeeze=False)
    for ax, sc in zip(axes[0], scs):
        for a in ARCH:
            if (sc, a, loss) in ERR:
                x, q = cdf(list(ERR[(sc, a, loss)].values()))
                ax.plot(x, q, lw=1.6, color=ACOL[a], label=a)
        if sc in MUSIC:
            x, q = cdf(MUSIC[sc]["e3"])
            ax.plot(x, q, lw=2.4, color="k", ls="--", label="MUSIC4")
        ax.set(xscale="log", xlim=(0.1, 50), xlabel="3D error [m]", title=sc); plain_log(ax)
        ax.grid(True, which="both", alpha=0.3)
    axes[0, 0].set_ylabel("empirical CDF")
    axes[0, -1].legend(fontsize=8, loc="lower right")
    fig.suptitle(f"{p} pipeline, size M, loss {loss}: CDF of the 3D error", x=0.01, ha="left")
    plt.tight_layout(); save(fig, f"v_{p}_cdf_{loss}.png"); plt.show()


def fig_quality_cost(T, p):
    # median against chart quality (KS) and training time; colour: scenario, marker: architecture, open: tri_mv
    if not len(T):
        return
    MK = dict(zip(ARCH, "o^sDvP*Xh"))
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), sharey=True)
    for _, r in T.iterrows():
        kw = dict(marker=MK[r["architecture"]], s=40, edgecolors=COL[r["scenario"]],
                  facecolors=COL[r["scenario"]] if r["loss"] == "tri" else "none")
        axes[0].scatter(r["ks"], r["median"], **kw)
        axes[1].scatter(r["minutes"], r["median"], **kw)
    axes[0].set(xlabel="Kruskal stress KS (lower is better)", ylabel="median 3D error [m]", yscale="log"); plain_log(axes[0], "y")
    axes[1].set(xlabel="training time [min]", xscale="log"); plain_log(axes[1])
    for ax in axes:
        ax.grid(True, which="both", alpha=0.3)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=COL[sc], marker="o", ls="", label=sc) for sc in SCEN if sc in set(T["scenario"])]
    h += [Line2D([], [], color="k", marker=MK[a], ls="", mfc="k", label=a) for a in ARCH if a in set(T["architecture"])]
    h += [Line2D([], [], color="k", marker="o", ls="", mfc="none", label="open: tri_mv")]
    axes[1].legend(handles=h, fontsize=8, loc="upper left", bbox_to_anchor=(1.02, 1), borderaxespad=0)
    fig.suptitle(f"{p} pipeline: error against chart quality and training time (TW and CT are above 0.95 for every run)", x=0.01, ha="left")
    plt.tight_layout(); save(fig, f"v_{p}_quality_cost.png"); plt.show()
"""),
    ("code", r"""
fig_medians(CSI, "csi", "tri")
"""),
    ("code", r"""
fig_medians(CSI, "csi", "tri_mv")
"""),
    ("code", r"""
fig_cdfs(CSI_ERR, "csi", "tri")
"""),
    ("code", r"""
fig_cdfs(CSI_ERR, "csi", "tri_mv")
"""),
    ("code", r"""
fig_groups(CSI, CSI_ERR, "csi", "tri")
"""),
    ("code", r"""
fig_groups(CSI, CSI_ERR, "csi", "tri_mv")
"""),
    ("code", r"""
fig_map(CSI, CSI_ERR, "csi", "tri")
"""),
    ("code", r"""
fig_map(CSI, CSI_ERR, "csi", "tri_mv")
"""),
    ("code", r"""
fig_heat(CSI, CSI_ERR, "csi", "tri")
"""),
    ("code", r"""
fig_smooth(CSI, CSI_ERR, "csi", "tri")
"""),
    ("code", r"""
fig_gauss(CSI, CSI_ERR, "csi", "tri")
"""),
    ("code", r"""
fig_heat(CSI, CSI_ERR, "csi", "tri_mv")
"""),
    ("code", r"""
fig_smooth(CSI, CSI_ERR, "csi", "tri_mv")
"""),
    ("code", r"""
fig_gauss(CSI, CSI_ERR, "csi", "tri_mv")
"""),
    ("code", r"""
fig_quality_cost(CSI, "csi")
"""),
    ("md", r"""
## V.3 feat pipeline (covariance + ADP, two branches)
The same screening and figures as V.2 (`src/charting/feat/models.py`).
"""),
    ("code", r"""
FEAT, FEAT_ERR = screening("feat")
"""),
    ("code", r"""
show_table(FEAT)
"""),
    ("code", r"""
best_summary(FEAT, "feat")
"""),
    ("code", r"""
fig_medians(FEAT, "feat", "tri")
"""),
    ("code", r"""
fig_medians(FEAT, "feat", "tri_mv")
"""),
    ("code", r"""
fig_cdfs(FEAT_ERR, "feat", "tri")
"""),
    ("code", r"""
fig_cdfs(FEAT_ERR, "feat", "tri_mv")
"""),
    ("code", r"""
fig_groups(FEAT, FEAT_ERR, "feat", "tri")
"""),
    ("code", r"""
fig_groups(FEAT, FEAT_ERR, "feat", "tri_mv")
"""),
    ("code", r"""
fig_map(FEAT, FEAT_ERR, "feat", "tri")
"""),
    ("code", r"""
fig_map(FEAT, FEAT_ERR, "feat", "tri_mv")
"""),
    ("code", r"""
fig_heat(FEAT, FEAT_ERR, "feat", "tri")
"""),
    ("code", r"""
fig_smooth(FEAT, FEAT_ERR, "feat", "tri")
"""),
    ("code", r"""
fig_gauss(FEAT, FEAT_ERR, "feat", "tri")
"""),
    ("code", r"""
fig_heat(FEAT, FEAT_ERR, "feat", "tri_mv")
"""),
    ("code", r"""
fig_smooth(FEAT, FEAT_ERR, "feat", "tri_mv")
"""),
    ("code", r"""
fig_gauss(FEAT, FEAT_ERR, "feat", "tri_mv")
"""),
    ("code", r"""
fig_quality_cost(FEAT, "feat")
"""),
    ("md", r"""
## Charting runs, raw table
Every run found in `results/charting/` (all pipelines, sizes and names).
"""),
    ("code", r"""
rows = []
for sc in SCEN:
    for f in sorted((ROOT / "results" / "charting" / sc).glob("*/*/metrics.json")):
        m = json.loads(f.read_text())
        rows.append({k: m.get(k) for k in ("scenario", "pipeline", "name", "eval_set", "n", "median", "p90", "p95", "rmse", "mae",
                                           "median_2d", "median_vert", "tw", "ct", "ks", "params", "train_s")})
RUNS = pd.DataFrame(rows)
print(f"{len(RUNS)} charting runs (all, raw)" if len(RUNS) else "no charting run yet")
RUNS.round(3)
"""),
    ("md", r"""
## V.4 Comparisons on the validation sources
### V.4.1 Loss tri against tri_mv
For every pipeline, scenario and architecture with both runs: median 3D error with tri and with tri_mv and the
paired bootstrap of tri_mv minus tri on the same sources (better: tri_mv significantly lower).
"""),
    ("code", r"""
def compare_losses(T, ERR, p):
    rows = []
    for (sc, a), t in (T.groupby(["scenario", "architecture"], sort=False) if len(T) else []):
        if (sc, a, "tri") not in ERR or (sc, a, "tri_mv") not in ERR:
            continue
        e0, e1 = ERR[(sc, a, "tri")], ERR[(sc, a, "tri_mv")]
        cm = [s for s in e0 if s in e1]
        d, ci = paired_bootstrap([e1[s] for s in cm], [e0[s] for s in cm])
        v = "better" if ci[1] < 0 else "worse" if ci[0] > 0 else "n.s."
        rows.append(dict(scenario=sc, architecture=a, tri=np.median(list(e0.values())), tri_mv=np.median(list(e1.values())),
                         p90_tri=np.percentile(list(e0.values()), 90), p90_tri_mv=np.percentile(list(e1.values()), 90),
                         diff=d, ci=f"[{ci[0]:+.2f}, {ci[1]:+.2f}]", verdict=v))
    C = pd.DataFrame(rows)
    if not len(C):
        print(f"{p}: tri against tri_mv when both runs exist (no pair yet)")
        return C
    print(f"\n{p}: median 3D error [m], tri_mv minus tri (paired bootstrap)")
    display(C.set_index(["scenario", "architecture"]).round(2))
    scs = [sc for sc in SCEN if sc in set(C["scenario"])]
    fig, axes = plt.subplots(1, len(scs), figsize=(5.4 * len(scs), 0.45 * len(ARCH) + 1.8), sharex=False, squeeze=False)
    for ax, sc in zip(axes[0], scs):
        c = C[C["scenario"] == sc].sort_values("tri", ascending=False)
        y = np.arange(len(c))
        for yi, (_, r) in zip(y, c.iterrows()):
            ax.plot([r["tri"], r["tri_mv"]], [yi, yi], color="0.6", lw=1.5, zorder=1)
        ax.scatter(c["tri"], y, color="k", s=40, zorder=2, label="tri")
        ax.scatter(c["tri_mv"], y, color=[VCOL[v] for v in c["verdict"]], marker="s", s=48, zorder=3, label="tri_mv")
        ax.set_yticks(y); ax.set_yticklabels(c["architecture"])
        ax.set(xscale="log", xlabel="median 3D error [m]", title=sc); plain_log(ax)
        ax.grid(True, axis="x", which="both", alpha=0.3)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color="k", marker="o", ls="", label="tri"),
         Line2D([], [], color=VCOL["better"], marker="s", ls="", label="tri_mv, significantly better than tri"),
         Line2D([], [], color=VCOL["n.s."], marker="s", ls="", label="tri_mv, not significantly different"),
         Line2D([], [], color=VCOL["worse"], marker="s", ls="", label="tri_mv, significantly worse than tri")]
    fig.legend(handles=h, loc="lower center", ncol=4, fontsize=8, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle(f"{p} pipeline, size M: loss tri against tri_mv, validation sources", x=0.01, ha="left")
    plt.tight_layout(rect=(0, 0.06, 1, 1)); save(fig, f"v4_{p}_tri_vs_trimv.png"); plt.show()
    return C
"""),
    ("code", r"""
LOSS_CSI = compare_losses(CSI, CSI_ERR, "csi")
"""),
    ("code", r"""
LOSS_FEAT = compare_losses(FEAT, FEAT_ERR, "feat")
"""),
    ("md", r"""
### V.4.2 Next comparisons
To be written: csi against feat, the finalists against MUSIC4 (paired bootstrap, LoS groups).

# Part T: test
Only at the end: the final models trained on train + val (80%), against MUSIC4 on the test sources.
"""),
]

nb = {"cells": [dict(cell_type="markdown" if k == "md" else "code", metadata={}, source=t.strip("\n"),
                     **({} if k == "md" else dict(outputs=[], execution_count=None))) for k, t in CELLS],
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
Path(__file__).resolve().parents[1].joinpath("04_preliminary_results.ipynb").write_text(json.dumps(nb, indent=1))
print(f"04_preliminary_results written, {len(CELLS)} cells")
