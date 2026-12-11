"""
Builds notebooks/00_scenes.ipynb (run from the repo root: python notebooks/make/make_00_scenes.py).
Edit the cells here, not in the notebook: the notebook is rewritten every time. One figure per cell.
"""
import json
from pathlib import Path

CELLS = [
    ("md", r"""
# 00 Scenes and trajectories
The scenes and the layouts of the scenarios (`configs/scenarios.json`): meshes (terrain, pavement, buildings, windows),
the sources and the drone trajectories. The scene and the layout are built if missing (`src/scene/layout.py`).

Trajectories, all planar (height measured from the ground under the first waypoint):
- `lawn`: serpentine at 20 m on a 20 x 20 m grid, lines along y, the same in every scene (also called `lawn20x20`);
- `lawn100`: serpentine at 100 m over the nodes of `lawn20x20` of `lawn` (same points, same order, no detours), with the
  same named subsets on the same points, so every flight exists at 20 m and at 100 m and the two differ only in height.
  The figures show the two heights apart.

The circle of the first datasets is used only by the screening (`notebooks/preliminary/`, data in `old/preliminary/`).

In `urbandlr` the drone stays over the delivered terrain and goes around the buildings that reach its height
(red in the top views: the tower and building 6); the lines of its serpentine run along y.

Subsets of the serpentine need no new ray tracing (`src/common/waypoints.py`): `lawn<L>x<S>` (coarser grid) and the
named subsets of the layout: `street` (waypoints that never fly over a building) and `lshape` (two sides of the rural
ring, more NLoS).

0. **Sizes and windows**: area, relief, buildings and windows of every scene in metres, and one row per building of
   `urbandlr`, numbered as in the plan.
1. **Top views**, one figure per trajectory or subset (`top_<name>.png`), every scene that has it side by side; the
   first waypoint is the star.
2. **3D views** (plotly) with the serpentine at 20 m only: rotate with the mouse, zoom with the wheel, click the legend
   to hide a layer; saved as standalone HTML.
3. **Line of sight**: geometric LoS of every link (`src/scene/nlos.py`, a ray test on the scene, 99.99-100% agreement
   with the ray tracing on the circles): share of NLoS links and of sources with fewer than 4 LoS waypoints (MUSIC4
   needs 4), per trajectory and subset.
4. **LoS maps**: per waypoint, the share of sources it sees; per source, how many waypoints see it.

Figures in `results/scenes/`. With many sources only MAX_SOURCES of them (random) are drawn.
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
import matplotlib
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from IPython.display import display
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
from src.scene.layout import make, builder, CONFIG
from src.scene.meshio import read_ply, sizes, sides, footprints
from src.common.waypoints import select, NAMED

SCENES = ["plain", "rural", "urbandlr"]
TRAJ = ["lawn", "lawn100"]
MAX_SOURCES = 5000
OUT = ROOT / "results" / "scenes"
OUT.mkdir(parents=True, exist_ok=True)
EARTH = matplotlib.colors.LinearSegmentedColormap.from_list("earth", ["#d8cfa4", "#9c8a55", "#6e5c32"])  # terrain, low to high
COLORS = {"ground": "#8fae6b", "paved": "#9a9a9a", "concrete": "#c9b9a6", "glass": "#1f77e6"}
HEIGHT = {"lawn": "20 m", "lawn100": "100 m"}
SUFFIX = {"lawn": "", "lawn100": "_100m"}                     # of the figure files
STYLE = {"lawn20x20": dict(c="#1f77b4", lw=0.7, ms=2, alpha=0.6), "lawn40x40": dict(c="#e8590c", lw=1.4, ms=3.5),
         "street": dict(c="#2ca02c", lw=3, ms=4), "lshape": dict(c="#9467bd", lw=2, ms=4)}
"""),
    ("md", "## Helpers"),
    ("code", r"""
def meshes(scene):
    d = ROOT / "scenes" / scene / "meshes"
    return {f.stem: read_ply(f) for f in sorted(d.glob("*.ply"))}


def ground_fn(M):
    v = np.vstack([V for k, (V, F) in M.items() if k.startswith("terrain")])
    lin, near = LinearNDInterpolator(v[:, :2], v[:, 2]), NearestNDInterpolator(v[:, :2], v[:, 2])

    def ground(xy):
        g = lin(xy)
        return np.where(np.isfinite(g), g, near(xy))
    return ground


def points(sc, ground):
    '''Sources and waypoints in the scene frame, z absolute: the layout stores heights above the ground (sources: under
    them; waypoints: under the first waypoint).'''
    z = np.load(make(sc))
    S, W = z["sources"].astype(float).copy(), z["waypoints"].astype(float).copy()
    S[:, 2] = ground(S[:, :2]) + S[:, 2]
    W[:, 2] = ground(W[:1, :2])[0] + W[:, 2]
    sub = {k: z[k].astype(int) for k in NAMED if k in z.files}
    return S, W, sub


def subsample(S):
    if len(S) <= MAX_SOURCES:
        return S
    return S[np.sort(np.random.default_rng(0).choice(len(S), MAX_SOURCES, replace=False))]


DATA = {}                                             # scene -> meshes, sources, {trajectory: waypoints}, {(trajectory, subset): idx}
for scene in SCENES:
    try:
        for t in TRAJ:
            make(f"{scene}_{t}")                      # scene and layouts, built if missing
    except Exception as e:                            # e.g. raw data of the scene missing
        print(f"{scene}: skipped ({e})")
        continue
    M = meshes(scene)
    g = ground_fn(M)
    Ws, subs = {}, {}
    for t in TRAJ:
        S, Ws[t], sub = points(f"{scene}_{t}", g)
        subs.update({(t, k): v for k, v in sub.items()})
        subs[(t, "lawn20x20")] = select(Ws[t], "lawn20x20")
        subs[(t, "lawn40x40")] = select(Ws[t], "lawn40x40")
    DATA[scene] = (M, S, Ws, subs)
    print(f"{scene}: {len(S)} sources, " + ", ".join(f"{t} {len(W)} wp at {W[0, 2]:.1f} m" for t, W in Ws.items())
          + "".join(f", {k} {len(v)} wp of {t}" for (t, k), v in subs.items()))
"""),
    ("md", r"""
## 0. Sizes and windows
Everything is measured on the meshes. *Sides*: smallest rectangle around the ground or the building. *Height*: highest
point of the building above the ground at its centre. A window is one glass pane.
"""),
    ("code", r"""
SIZES, rows = {}, []
for scene, (M, S, Ws, subs) in DATA.items():
    SIZES[scene] = B = pd.DataFrame(sizes(M))
    V = np.vstack([v for k, (v, f) in M.items() if k.startswith("terrain")])
    from shapely.geometry import MultiPoint
    L, W = sides(MultiPoint(V[:, :2]).convex_hull)
    rows.append({"scene": scene, "long side [m]": L, "short side [m]": W, "relief [m]": np.ptp(V[:, 2]), "buildings": len(B),
                 "lowest [m]": B["height [m]"].min() if len(B) else np.nan, "highest [m]": B["height [m]"].max() if len(B) else np.nan,
                 "windows": int(B["windows"].sum()) if len(B) else 0, "buildings with windows": int((B["windows"] > 0).sum()) if len(B) else 0,
                 "glass [m2]": B["glass [m2]"].sum() if len(B) else 0.0})
TAB0 = pd.DataFrame(rows)
TAB0.to_csv(OUT / "sizes.csv", index=False)
display(TAB0.style.format(precision=1, na_rep="").hide(axis="index"))
if "urbandlr" in SIZES:
    SIZES["urbandlr"].to_csv(OUT / "urbandlr_buildings.csv", index=False)
    display(SIZES["urbandlr"].style.format(precision=1).hide(axis="index"))
"""),
    ("code", r"""
if "urbandlr" in DATA:                                # plan of urbandlr: buildings numbered as in the table, windows in blue
    M, B = DATA["urbandlr"][0], SIZES["urbandlr"]
    fig, ax = plt.subplots(figsize=(9, 8))
    for r, p in zip(B.itertuples(index=False), footprints(*M["buildings_concrete"])):
        ax.fill(*p.exterior.xy, color="#c9b9a6" if r.windows else "#dddddd", ec="0.4", lw=0.6)
        for q in p.interiors:
            ax.fill(*q.xy, color="white")
        x, y = p.representative_point().coords[0]
        ax.text(x, y, f"{r.building}" + (f"\n{r.windows} windows" if r.windows else ""), ha="center", va="center", fontsize=9)
    V, F = M["windows_glass"]
    for k, f in enumerate(F):
        ax.plot(V[f, 0], V[f, 1], "-", c="#1f77e6", lw=3, solid_capstyle="butt", label="windows" if k == 0 else None)
    ax.set_aspect("equal"); ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]"); ax.legend(loc="lower left")
    ax.set_title(f"urbandlr: {len(B)} buildings, {B.windows.sum()} windows on {(B.windows > 0).sum()} of them")
    plt.tight_layout(); fig.savefig(OUT / "urbandlr_windows.png", dpi=150, facecolor="white"); plt.show()
"""),
    ("md", r"""
## 1. Top views
One figure per subset and height: terrain height (earth tones), buildings (grey), windows (blue), sources (green),
waypoints in flight order. Red: buildings the drone goes around. At 100 m the nodes are those of `lawn20x20` at 20 m
(only the height changes); where `lawn` has no node (over a tall building) `lawn100` has none either and flies straight
over it.
"""),
    ("code", r"""
def background(ax, scene):
    M, S, Ws, subs = DATA[scene]
    T = [(V, F) for k, (V, F) in M.items() if k.startswith("terrain")]
    zt = np.concatenate([V[:, 2] for V, F in T])
    for V, F in T:                                    # terrain: height above its lowest point, earth tones
        tc = ax.tripcolor(V[:, 0], V[:, 1], F, V[:, 2] - zt.min(), cmap=EARTH, shading="gouraud",
                          vmin=0, vmax=max(np.ptp(zt), 0.1))
    plt.colorbar(tc, ax=ax, shrink=0.6, label="terrain height [m]")
    for k, (V, F) in M.items():                       # buildings one colour, windows another
        if not k.startswith("terrain"):
            ax.tripcolor(V[:, 0], V[:, 1], F, facecolors=np.ones(len(F)), cmap=matplotlib.colors.ListedColormap(
                ["#5aa9e6" if "glass" in k else "#8c8c8c"]), edgecolors="none")
    s = subsample(S)
    ax.scatter(s[:, 0], s[:, 1], s=0.3, c="#2f6b3a", alpha=0.4)
    ax.set_aspect("equal"); ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")


def waypoints_of(scene, t, name):                     # waypoints of the subset in flight order, None if missing
    M, S, Ws, subs = DATA[scene]
    return Ws[t][subs[(t, name)]] if (t, name) in subs else None


for name, t in [(n, t) for n in ["lawn20x20", "lawn40x40"] for t in TRAJ]:     # the other subsets: section 5
    scenes = [sc for sc in DATA if waypoints_of(sc, t, name) is not None]
    if not scenes:
        continue
    fig, axes = plt.subplots(1, len(scenes), figsize=(6.2 * len(scenes), 5.4), squeeze=False)
    st = dict(STYLE[name]); c = st.pop("c"); st.pop("alpha", None); st.pop("ls", None)
    for ax, scene in zip(axes[0], scenes):
        W = waypoints_of(scene, t, name)
        background(ax, scene)
        if hasattr(builder(scene), "tall"):           # what the drone goes around at this height
            g = builder(scene).tall(W[0, 2] - builder(scene).CLEARANCE)
            for p in getattr(g, "geoms", [g]):
                ax.fill(*p.exterior.xy, color="#d62728", zorder=4)
        ax.plot(W[:, 0], W[:, 1], "-o", color=c, zorder=5, **dict(st, lw=max(st["lw"], 1.5), ms=max(st["ms"], 3)))
        ax.plot(*W[0, :2], "*", color=c, ms=16, zorder=6, markeredgecolor="k")
        n = len(np.unique(W[:, :2], axis=0))
        ax.set_title(f"{scene}: {name} at {HEIGHT[t]}, {n} waypoints", fontsize=10)
    fig.suptitle(f"{name} at {HEIGHT[t]}", x=0.01, ha="left")
    plt.tight_layout(); fig.savefig(OUT / f"top_{name}{SUFFIX[t]}.png", dpi=150, facecolor="white", bbox_inches="tight"); plt.show()
"""),
    ("md", "## 2. 3D views"),
    ("code", r"""
def figure3d(scene):
    M, S, Ws, subs = DATA[scene]
    fig = go.Figure()
    for k, (V, F) in M.items():
        fig.add_trace(go.Mesh3d(x=V[:, 0], y=V[:, 1], z=V[:, 2], i=F[:, 0], j=F[:, 1], k=F[:, 2],
                                color=next((c for n, c in COLORS.items() if n in k), "#b0b0b0"),
                                opacity=1.0, flatshading=True, name=k, showlegend=True,
                                lighting=dict(ambient=0.55, diffuse=0.7), hoverinfo="skip"))
    s = subsample(S)
    fig.add_trace(go.Scatter3d(x=s[:, 0], y=s[:, 1], z=s[:, 2], mode="markers", name=f"sources ({len(s)} of {len(S)})",
                               marker=dict(size=2, color=s[:, 2], colorscale="Viridis", showscale=False)))
    t = "lawn20x20"                                   # only this serpentine: the others are in the top views
    W = Ws["lawn"][subs[("lawn", t)]]
    fig.add_trace(go.Scatter3d(x=W[:, 0], y=W[:, 1], z=W[:, 2], mode="lines+markers", name=f"{t} at 20 m ({len(W)})",
                               line=dict(color=STYLE[t]["c"], width=4), marker=dict(size=2.5, color=STYLE[t]["c"])))
    fig.update_layout(title=scene, height=750, margin=dict(l=0, r=0, t=40, b=0), legend=dict(itemsizing="constant"),
                      scene=dict(aspectmode="data", xaxis_title="x [m]", yaxis_title="y [m]", zaxis_title="z [m]"))
    fig.write_html(OUT / f"{scene}.html", include_plotlyjs="cdn")
    print(f"saved {OUT / f'{scene}.html'}")
    return fig


for scene in DATA:
    figure3d(scene).show()
"""),
    ("md", r"""
## 3. Line of sight per trajectory
Geometric LoS (`src/scene/nlos.py`), computed once and kept in `results/scenes/los_<scenario>.npz` (computed again
when the layout is newer). *NLoS links*: share of source-waypoint pairs without a direct path. *< 4 LoS*: share of
sources that see fewer than 4 waypoints, where MUSIC4 cannot triangulate with LoS angles only. Whether the NLoS links
are audible (above eta) is known only after the receiver.
"""),
    ("code", r"""
from src.scene.nlos import los as los_geometric


def los_of(sc):
    f, lay = OUT / f"los_{sc}.npz", make(sc)
    if f.exists() and f.stat().st_mtime > Path(lay).stat().st_mtime:
        return np.load(f)["los"]
    L = los_geometric(sc)
    np.savez(f, los=L, waypoints=np.load(lay)["waypoints"])
    return L


LOS, rows = {}, []
for scene, (M, S, Ws, subs) in DATA.items():
    for t in TRAJ:
        sc = f"{scene}_{t}"
        LOS[sc] = L = los_of(sc)
        sets = {"all": np.arange(L.shape[1])}
        sets.update({k: idx for (tt, k), idx in subs.items() if tt == t})
        for k, idx in sets.items():
            l = L[:, idx]
            n = l.sum(1)
            rows.append(dict(scene=scene, trajectory=t, height=HEIGHT[t], subset=k, W=len(idx), **{
                "NLoS links %": 100 * (1 - l.mean()), "sources without LoS %": 100 * (n == 0).mean(),
                "sources with < 4 LoS %": 100 * (n < 4).mean()}))
TAB = pd.DataFrame(rows)
TAB.to_csv(OUT / "los_table.csv", index=False)
display(TAB.style.format(precision=1).hide(axis="index"))
"""),
    ("md", r"""
## 4. LoS maps
One figure per height, the same columns: at 20 m (`lawn`) and at 100 m (`lawn100`, the same nodes and subsets). Top:
every waypoint coloured by the share of sources it sees in LoS. Bottom: every source coloured by the number of
waypoints that see it (clipped at 4: red sources are the ones where MUSIC4 lacks LoS angles), one column per
(scene, subset) in `MAP`.
"""),
    ("code", r"""
MAP = [("plain", "lawn20x20"), ("rural", "street"), ("rural", "lshape"),
       ("urbandlr", "lawn20x20"), ("urbandlr", "street"), ("urbandlr", "around6")]
CMAP4 = matplotlib.colors.ListedColormap(["#b2182b", "#ef8a62", "#fddbc7", "#d1e5f0", "#4393c3"])


def los_maps(t):
    # the LoS maps of MAP for the flights at one height
    cols = [(scene, k) for scene, k in MAP if scene in DATA and (t, k) in DATA[scene][3]]
    fig, axes = plt.subplots(2, len(cols), figsize=(5.6 * len(cols), 10.4), squeeze=False)
    for j, (scene, k) in enumerate(cols):
        M, S, Ws, subs = DATA[scene]
        idx = subs[(t, k)]
        W, l = Ws[t][idx], LOS[f"{scene}_{t}"][:, idx]
        for r in range(2):
            ax = axes[r, j]
            for name, (V, F) in M.items():
                if not name.startswith("terrain"):
                    ax.tripcolor(V[:, 0], V[:, 1], F, facecolors=np.ones(len(F)), cmap=matplotlib.colors.ListedColormap(
                        ["#5aa9e6" if "glass" in name else "#8c8c8c"]), edgecolors="none")
            ax.set_aspect("equal"); ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")
        a = axes[0, j]
        a.scatter(S[:, 0], S[:, 1], s=0.2, c="0.85")
        a.plot(W[:, 0], W[:, 1], "-", c="0.5", lw=0.6)
        sc_ = a.scatter(W[:, 0], W[:, 1], c=100 * l.mean(0), cmap="viridis", vmin=0, vmax=100, s=40, zorder=5, edgecolors="k", linewidths=0.3)
        plt.colorbar(sc_, ax=a, shrink=0.6, label="sources in LoS [%]")
        a.set_title(f"{scene}: {k} at {HEIGHT[t]}, {len(idx)} wp\nLoS per waypoint", fontsize=10)
        a = axes[1, j]
        n = np.minimum(l.sum(1), 4)
        sc_ = a.scatter(S[:, 0], S[:, 1], c=n, cmap=CMAP4, vmin=-0.5, vmax=4.5, s=1.5)
        a.plot(W[:, 0], W[:, 1], "-o", c="k", lw=0.8, ms=2)
        cb = plt.colorbar(sc_, ax=a, shrink=0.6, ticks=range(5), label="LoS waypoints per source")
        cb.ax.set_yticklabels(["0", "1", "2", "3", ">= 4"])
        a.set_title(f"{scene}: {k} at {HEIGHT[t]}\n{100 * (l.sum(1) < 4).mean():.1f}% of sources with < 4 LoS", fontsize=10)
    fig.suptitle(f"Line of sight, flights at {HEIGHT[t]}", x=0.01, ha="left", fontsize=16, fontweight="bold")
    plt.tight_layout(); fig.savefig(OUT / f"los_maps{SUFFIX[t]}.png", dpi=150, facecolor="white", bbox_inches="tight"); plt.show()
"""),
    ("code", "los_maps(\"lawn\")"),
    ("code", "los_maps(\"lawn100\")"),
    ("md", r"""
## 5. Trajectories and subsets
Every scene with its options, one figure per height: lawn20x20, the named subsets of its serpentine
(`configs/scenarios.json`, the same name means the same idea in every scene) and lawn40x40. At 100 m the same options on
the same nodes (`lawn100`, its own ray tracing). Every subset uses waypoints of the traced serpentine of its height, so
it needs no new ray tracing. Above every panel: number of waypoints, share of NLoS links, sources with
fewer than 4 LoS waypoints (where MUSIC4 lacks LoS angles) and sources with none. The star is the first waypoint.
"""),
    ("code", r"""
SUBC = {"lawn20x20": "#1f77b4", "street": "#2ca02c", "cross": "#8c564b", "lshape": "#9467bd", "around6": "#bcbd22", "half": "#ff7f0e",
        "perimeter": "#17becf", "corners": "#d62728", "square": "#e377c2", "lawn40x40": "#e8590c"}
RING = {"perimeter", "corners", "square", "around6"}           # closed flights
OPTS = {sc: ["lawn20x20"] + [k for k in NAMED if ("lawn", k) in DATA[sc][3]] + ["lawn40x40"] for sc in DATA}
ncol = max(map(len, OPTS.values()))
rows = []
for t in TRAJ:
    fig, axes = plt.subplots(len(OPTS), ncol, figsize=(4.6 * ncol, 4.6 * len(OPTS)), squeeze=False)
    for r, (scene, opts) in enumerate(OPTS.items()):
        M, S, Ws, subs = DATA[scene]
        fp = builder(scene).footprint() if hasattr(builder(scene), "footprint") else None
        grid = Ws[t][select(Ws[t], "lawn20x20", f"{scene}_{t}")]
        for c in range(ncol):
            a = axes[r, c]
            a.axis("off")
            if c >= len(opts):
                continue
            k = opts[c]
            idx = select(Ws[t], k, f"{scene}_{t}")
            W, L = Ws[t][idx], LOS[f"{scene}_{t}"][:, idx]
            P = np.r_[W, W[:1]] if k in RING or (k == "street" and scene == "rural") else W
            n = L.sum(1)
            s = subsample(S)
            a.scatter(s[:, 0], s[:, 1], s=0.2, c="0.82")
            if fp is not None:
                for g in getattr(fp, "geoms", [fp]):
                    a.fill(*g.exterior.xy, color="#8c8c8c", alpha=0.8)
            a.plot(grid[:, 0], grid[:, 1], "-", c="0.75", lw=0.5)
            a.plot(P[:, 0], P[:, 1], "-o", c=SUBC.get(k, "k"), ms=3.5, lw=2, zorder=5)
            a.plot(*W[0, :2], "*", c=SUBC.get(k, "k"), ms=15, mec="k", zorder=6)
            a.set_aspect("equal"); a.set_xticks([]); a.set_yticks([]); a.axis("on")
            a.set_title(f"{scene}: {k} at {HEIGHT[t]}, {L.shape[1]} wp\nNLoS {100 * (1 - L.mean()):.0f}%, "
                        f"< 4 LoS {100 * (n < 4).mean():.1f}%, no LoS {100 * (n == 0).mean():.1f}%", fontsize=10)
            rows.append(dict(scene=scene, height=HEIGHT[t], option=k, W=L.shape[1], **{"NLoS links %": 100 * (1 - L.mean()),
                             "sources with < 4 LoS %": 100 * (n < 4).mean(), "sources without LoS %": 100 * (n == 0).mean()}))
    fig.suptitle(f"Flights at {HEIGHT[t]}", x=0.01, ha="left")
    plt.tight_layout(); fig.savefig(OUT / f"subsets{SUFFIX[t]}.png", dpi=150, facecolor="white", bbox_inches="tight"); plt.show()
display(pd.DataFrame(rows).style.format(precision=1).hide(axis="index"))
"""),
]

nb = {"cells": [dict(cell_type="markdown" if k == "md" else "code", metadata={}, source=t.strip("\n"),
                     **({} if k == "md" else dict(outputs=[], execution_count=None))) for k, t in CELLS],
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
Path(__file__).resolve().parents[1].joinpath("00_scenes.ipynb").write_text(json.dumps(nb, indent=1))
