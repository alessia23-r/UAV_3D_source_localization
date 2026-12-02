"""
Plain scene (scenario 1): the real terrain of a 100 x 100 m window of the DLR site, no buildings.

Raw data (data/raw/, not in git, see README):
    dgm1_669_5328.tif     DGM1 of the Bavarian survey, 1 m digital terrain model of the 1 km tile 669/5328 (UTM32N)
    atkis_clipped.gpkg    ATKIS Basis-DLM of the same area: road axes and squares, for the paved part of the ground
Steps
1. Heights: the DGM sampled bilinearly on a regular grid of step STEP (2 m, the step chosen by the mesh convergence
   test), z = DGM - Z0 (Z0 = 565.12 m, the reference height of the site frame). The grid nodes are the ones of the
   500 x 500 m square of the site (SQ, plus BUFFER), only the part around the window is built.
2. Triangles: two per cell. A cell goes to terrain_paved if its centre lies on an ATKIS road (axis buffered by the
   road width) or square, else to terrain_ground. The two meshes share their border vertices (no step, no double layer).
3. Crop: the triangles whose centroid is inside the window (tile frame x 50-150, y 300-400) are kept.
4. Terrain grid: the DGM on the whole square at 2 m, for the ground height under sources and waypoints.
Flight area: the window. Sources: uniform in the window, drawn in batches of 300 (seed SOURCE_SEED), heights uniform in
[H_MIN, H_MAX] (seed SOURCE_SEED + 1), as the first version of the thesis (its first 1000 sources are those of scenario 1).
Frame of the scene: UTM32N minus ORIGIN (x, y), z above Z0. Output scenes/plain/: meshes/*.ply, scene.xml,
terrain_grid.npz. The result is identical to the scene_v3 of the first version of the thesis (scenes/scenario1).

    python -m src.scene.build_plain [--force]
"""
import argparse
from pathlib import Path

import numpy as np

from src.common.config import SOURCE_SEED, H_MIN, H_MAX
from src.scene.meshio import write_ply, write_xml, done

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "scenes" / "plain"

ORIGIN_X, ORIGIN_Y, Z0 = 667995.01, 5327978.57, 565.12          # site frame (UTM32N) and reference height
SQ_E, SQ_N = (669343.0, 669843.0), (5328020.0, 5328520.0)         # 500 x 500 m square of the site
BUFFER, STEP, GRID_STEP = 20.0, 2.0, 2.0
WINDOW_TILE = dict(x=(50.0, 150.0), y=(300.0, 400.0))              # in the square (tile frame)
LINE_WIDTHS = {"L_42003_Strassenachse": 6.0, "L_42008_Fahrwegachse": 4.0,
               "L_53007_Flugverkehrsanlage": 30.0, "L_53003_WegPfadSteig": 2.0}
POLY_LAYERS = ["F_42015_Flugverkehr", "F_42009_Platz"]


def dgm_sampler():
    import rasterio
    from rasterio.windows import from_bounds
    dgm = rasterio.open(RAW / "dgm1_669_5328.tif")
    win = from_bounds(SQ_E[0] - BUFFER, SQ_N[0] - BUFFER, SQ_E[1] + BUFFER, SQ_N[1] + BUFFER, transform=dgm.transform)
    arr = dgm.read(1, window=win, boundless=True, fill_value=np.nan).astype(float)
    if dgm.nodata is not None:
        arr = np.where(arr == dgm.nodata, np.nan, arr)
    wt = dgm.window_transform(win)
    H, W = arr.shape

    def z(E, N):
        col = (np.ravel(E) - wt.c) / wt.a - 0.5
        row = (np.ravel(N) - wt.f) / wt.e - 0.5
        c0, r0 = np.floor(col).astype(int), np.floor(row).astype(int)
        fc, fr = col - c0, row - r0
        g = lambda r, c: arr[np.clip(r, 0, H - 1), np.clip(c, 0, W - 1)]   # noqa: E731
        top = g(r0, c0) * (1 - fc) + g(r0, c0 + 1) * fc
        bot = g(r0 + 1, c0) * (1 - fc) + g(r0 + 1, c0 + 1) * fc
        return top * (1 - fr) + bot * fr - Z0
    return z


def paved_polygons():
    import geopandas as gpd
    from shapely.geometry import box, Polygon, MultiPolygon
    from shapely.ops import unary_union
    parts = []
    for layer, width in LINE_WIDTHS.items():
        parts += gpd.read_file(RAW / "atkis_clipped.gpkg", layer=layer).geometry.buffer(width / 2).tolist()
    for layer in POLY_LAYERS:
        parts += gpd.read_file(RAW / "atkis_clipped.gpkg", layer=layer).geometry.tolist()
    g = unary_union(parts).intersection(box(SQ_E[0], SQ_N[0], SQ_E[1], SQ_N[1]))
    if isinstance(g, Polygon):
        return [g]
    return [p for p in getattr(g, "geoms", []) if isinstance(p, Polygon)] if not isinstance(g, MultiPolygon) \
        else list(g.geoms)


def crop(V, F, box):
    c = V[F].mean(1)
    keep = F[(c[:, 0] >= box[0]) & (c[:, 0] <= box[1]) & (c[:, 1] >= box[2]) & (c[:, 1] <= box[3])]
    used, inv = np.unique(keep, return_inverse=True)
    return V[used], inv.reshape(-1, 3)


def build(force=False):
    if done(OUT, force):
        return OUT
    from affine import Affine
    from rasterio.features import rasterize
    z = dgm_sampler()
    box = window()

    # 1. grid nodes of the whole square, only the part around the window
    mx = np.arange(SQ_E[0] - BUFFER, SQ_E[1] + BUFFER + STEP, STEP)
    my = np.arange(SQ_N[0] - BUFFER, SQ_N[1] + BUFFER + STEP, STEP)

    def rng(lo, hi, origin, full):
        i0 = int(np.floor((lo + origin - full[0]) / STEP)) - 2
        i1 = int(np.ceil((hi + origin - full[0]) / STEP)) + 2
        return max(0, i0), min(len(full) - 1, i1)
    i0, i1 = rng(box[0], box[1], ORIGIN_X, mx)
    j0, j1 = rng(box[2], box[3], ORIGIN_Y, my)
    mx, my = mx[i0:i1 + 1], my[j0:j1 + 1]
    ME, MN = np.meshgrid(mx, my)
    MZ = z(ME, MN).reshape(ME.shape)
    MZ[~np.isfinite(MZ)] = np.nanmedian(MZ)
    ny, nx = ME.shape
    V = np.column_stack([(ME - ORIGIN_X).ravel(), (MN - ORIGIN_Y).ravel(), MZ.ravel()])

    # 2. two triangles per cell, paved or ground from the cell centre
    paved = rasterize([(p, 1) for p in paved_polygons()], out_shape=(ny - 1, nx - 1),
                      transform=Affine(STEP, 0, mx[0], 0, -STEP, my[-1]), fill=0, dtype="uint8")[::-1].astype(bool)
    J, I = np.meshgrid(np.arange(ny - 1), np.arange(nx - 1), indexing="ij")
    v0 = J * nx + I
    T = np.stack([np.stack([v0, v0 + nx, v0 + 1], -1), np.stack([v0 + 1, v0 + nx, v0 + nx + 1], -1)], 2)

    # 3. each mesh on its own vertices (float32, as written), then the crop
    shapes = []
    for sid, mid, faces in (("terrain_ground", "ground_material", T[~paved].reshape(-1, 3)),
                            ("terrain_paved", "pavement_material", T[paved].reshape(-1, 3))):
        used, inv = np.unique(faces, return_inverse=True)
        cv, cf = crop(V[used].astype(np.float32).astype(float), inv.reshape(-1, 3), box)
        if len(cf):
            write_ply(OUT / "meshes" / f"{sid}.ply", cv, cf)
            shapes.append((sid, mid))
            print(f"  {sid}: {len(cf)} triangles")
    write_xml(OUT, shapes)

    # 4. terrain grid on the whole square
    xs = np.arange(SQ_E[0] - BUFFER, SQ_E[1] + BUFFER + GRID_STEP, GRID_STEP)
    ys = np.arange(SQ_N[0] - BUFFER, SQ_N[1] + BUFFER + GRID_STEP, GRID_STEP)
    EE, NN = np.meshgrid(xs, ys)
    ZZ = z(EE, NN).reshape(EE.shape)
    ZZ[~np.isfinite(ZZ)] = np.nanmedian(ZZ)
    np.savez(OUT / "terrain_grid.npz", x0=float(xs[0] - ORIGIN_X), y0=float(ys[0] - ORIGIN_Y), step=float(GRID_STEP),
             Z=ZZ.astype(np.float32))
    print(f"plain -> {OUT}")
    return OUT


def window():
    tx, ty = SQ_E[0] - ORIGIN_X, SQ_N[0] - ORIGIN_Y
    return WINDOW_TILE["x"][0] + tx, WINDOW_TILE["x"][1] + tx, WINDOW_TILE["y"][0] + ty, WINDOW_TILE["y"][1] + ty


def area():
    """Flight area: the window (axis u along x, v along y)."""
    x0, x1, y0, y1 = window()
    return dict(o=np.array([x0, y0]), u=np.array([1.0, 0.0]), v=np.array([0.0, 1.0]), Lu=x1 - x0, Lv=y1 - y0)


def sources(density, batch=300):
    """(n, 2) positions and (n,) heights above ground, n = density x window area."""
    x0, x1, y0, y1 = window()
    n = int(round(density * (x1 - x0) * (y1 - y0)))
    rng = np.random.default_rng(SOURCE_SEED)
    xy = []
    while len(xy) < n:
        cx, cy = rng.uniform(x0, x1, batch), rng.uniform(y0, y1, batch)
        xy.extend(zip(cx, cy))
    return np.array(xy[:n]), np.random.default_rng(SOURCE_SEED + 1).uniform(H_MIN, H_MAX, n)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    build(ap.parse_args().force)
