"""
Layout of scenario 2, in the frame of scenes/scenario2/scene.xml.
1. Terrain grid: the terrain mesh sampled on a 1 m grid (linear interpolation,
   nearest value outside), format x0, y0, step, Z as scenario 1.
2. Free area: the terrain outline pulled in by EDGE_MARGIN, minus the building
   footprint grown by BUILDING_MARGIN (footprint = all building triangles seen from above).
3. Sources: same density as scenario 1 (1000 on 100 x 100 m), uniform in the
   free area (seed 42), heights uniform in [H_MIN, H_MAX] (seed 43).
4. Trajectory: lawnmower with the scenario 1 spacings (lines every 20 m,
   waypoints every 10 m) along the long side of the terrain, centred on it.

Run from the repo root: python -m src.scene.make_layout_scenario2
Output: scenes/scenario2/terrain_grid.npz, layout.npz; figure in results/scenes/
"""
from pathlib import Path

import numpy as np
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
from scipy.spatial import ConvexHull
from shapely.geometry import Point, Polygon
from shapely.ops import unary_union
from shapely.prepared import prep
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.common.config import DRONE_ALTITUDE, SOURCE_SEED, H_MIN, H_MAX

ROOT = Path(__file__).resolve().parents[2]
SCENE_DIR = ROOT / "scenes" / "scenario2"
MESH_DIR = SCENE_DIR / "meshes"
FIG_DIR = ROOT / "results" / "scenes"

DENSITY = 1000 / (100.0 * 100.0)     # sources per m2, as scenario 1
BUILDING_MARGIN = 1.0                 # sources at least 1 m from the building
EDGE_MARGIN = 0.5                     # and 0.5 m inside the terrain edge
LINE_SPACING, WAYPOINT_SPACING = 20.0, 10.0
GRID_STEP = 1.0


def read_ply(path):
    with open(path, "rb") as f:
        h = b""
        while not h.endswith(b"end_header\n"):
            h += f.read(1)
        nv = int(h.split(b"element vertex ")[1].split()[0])
        nf = int(h.split(b"element face ")[1].split()[0])
        V = np.frombuffer(f.read(12 * nv), "<f4").reshape(-1, 3).astype(float)
        F = np.frombuffer(f.read(13 * nf), dtype=[("n", "u1"), ("i", "<i4", (3,))])["i"].astype(np.int64)
    return V, F


def terrain_rectangle(xy):
    """Minimum area rectangle of the terrain: long axis u, short axis v, extents and outline."""
    P = xy[ConvexHull(xy).vertices]
    best = None
    for k in range(len(P)):
        e = P[(k + 1) % len(P)] - P[k]
        u = e / np.linalg.norm(e)
        v = np.array([-u[1], u[0]])
        a, b = P @ u, P @ v
        area = np.ptp(a) * np.ptp(b)
        if best is None or area < best[0]:
            best = (area, u, v, a.min(), a.max(), b.min(), b.max())
    _, u, v, a0, a1, b0, b1 = best
    if a1 - a0 < b1 - b0:                                   # u along the long side
        u, v = v, u
    if u[0] < 0:                                            # u towards +x
        u = -u
    v = np.array([-u[1], u[0]])                             # v = u turned by +90 deg
    a, b = P @ u, P @ v
    return u, v, (a.min(), a.max()), (b.min(), b.max()), Polygon(P)


def main():
    Vt, _ = read_ply(MESH_DIR / "terrain_ground.ply")
    Vb, Fb = read_ply(MESH_DIR / "buildings_concrete.ply")
    Vw, Fw = read_ply(MESH_DIR / "windows_glass.ply")

    # 1) terrain grid
    lin = LinearNDInterpolator(Vt[:, :2], Vt[:, 2])
    near = NearestNDInterpolator(Vt[:, :2], Vt[:, 2])
    xs = np.arange(np.floor(Vt[:, 0].min()), np.ceil(Vt[:, 0].max()) + GRID_STEP, GRID_STEP)
    ys = np.arange(np.floor(Vt[:, 1].min()), np.ceil(Vt[:, 1].max()) + GRID_STEP, GRID_STEP)
    X, Y = np.meshgrid(xs, ys)
    Z = lin(X, Y)
    bad = ~np.isfinite(Z)
    Z[bad] = near(X[bad], Y[bad])
    np.savez(SCENE_DIR / "terrain_grid.npz", x0=float(xs[0]), y0=float(ys[0]), step=float(GRID_STEP),
             Z=Z.astype(np.float32))
    print(f"terrain grid {Z.shape[1]} x {Z.shape[0]} at {GRID_STEP:g} m")

    # 2) free area
    u, v, (a0, a1), (b0, b1), terrain = terrain_rectangle(Vt[:, :2])
    tri = np.vstack([Vb[Fb], Vw[Fw]])[:, :, :2]
    cr = np.abs((tri[:, 1, 0] - tri[:, 0, 0]) * (tri[:, 2, 1] - tri[:, 0, 1])
                - (tri[:, 1, 1] - tri[:, 0, 1]) * (tri[:, 2, 0] - tri[:, 0, 0]))
    footprint = unary_union([Polygon(t) for t in tri[cr > 1e-6]]).buffer(0)
    free = terrain.buffer(-EDGE_MARGIN).difference(footprint.buffer(BUILDING_MARGIN))
    n_src = int(round(DENSITY * free.area))
    print(f"terrain {terrain.area:.0f} m2, building {footprint.area:.0f} m2, "
          f"free {free.area:.0f} m2 -> {n_src} sources")

    # 3) sources uniform in the free area, then heights
    rng = np.random.default_rng(SOURCE_SEED)
    pf = prep(free)
    lo, hi = np.array(free.bounds[:2]), np.array(free.bounds[2:])
    src = []
    while len(src) < n_src:
        c = lo + rng.random(2) * (hi - lo)
        if pf.contains(Point(c)):
            src.append(c)
    src = np.array(src)
    heights = np.random.default_rng(SOURCE_SEED + 1).uniform(H_MIN, H_MAX, n_src)
    sources = np.c_[src, heights]

    # 4) lawnmower along the long side, centred on the rectangle
    Lu, Lv = a1 - a0, b1 - b0
    n_lines = int(np.floor(Lv / LINE_SPACING)) + 1
    n_pts = int(np.floor(Lu / WAYPOINT_SPACING)) + 1
    su = a0 + (Lu - (n_pts - 1) * WAYPOINT_SPACING) / 2
    sv = b0 + (Lv - (n_lines - 1) * LINE_SPACING) / 2
    wp = []
    for i in range(n_lines):
        cols = range(n_pts) if i % 2 == 0 else range(n_pts - 1, -1, -1)
        for j in cols:
            p = (su + j * WAYPOINT_SPACING) * u + (sv + i * LINE_SPACING) * v
            wp.append((p[0], p[1], DRONE_ALTITUDE))
    waypoints = np.array(wp)
    print(f"trajectory: {n_lines} lines x {n_pts} waypoints = {len(waypoints)}")

    np.savez(SCENE_DIR / "layout.npz", sources=sources, heights=heights, waypoints=waypoints,
             u=u, v=v, rect_u=(a0, a1), rect_v=(b0, b1), density=DENSITY, seed=SOURCE_SEED,
             building_margin=BUILDING_MARGIN, edge_margin=EDGE_MARGIN,
             line_spacing=LINE_SPACING, waypoint_spacing=WAYPOINT_SPACING)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.add_patch(plt.Polygon(np.array(terrain.exterior.coords), fc="#e8efd8", ec="0.4", lw=1))
    for g in getattr(footprint, "geoms", [footprint]):
        ax.add_patch(plt.Polygon(np.array(g.exterior.coords), fc="#bfa87a", ec="none"))
    sc = ax.scatter(sources[:, 0], sources[:, 1], c=heights, s=5, cmap="viridis")
    plt.colorbar(sc, ax=ax, shrink=0.7, label="source height above ground [m]")
    ax.plot(waypoints[:, 0], waypoints[:, 1], "-o", color="#e8590c", ms=3, lw=1)
    ax.set_aspect("equal"); ax.set_xlabel("x scene [m]"); ax.set_ylabel("y scene [m]")
    ax.set_title(f"scenario 2: {n_src} sources, {len(waypoints)} waypoints")
    fig.savefig(FIG_DIR / "layout_scenario2.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()