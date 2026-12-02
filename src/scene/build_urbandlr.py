"""
Urban scene of the DLR campus (scenario 3): terrain and buildings of the site, from the STL delivered by DLR.

Raw data (data/raw/, not in git, see README):
    DLR_Geom_3.stl        terrain and buildings of the site, millimetres, one triangle soup (DLR_Geom_3.3mf holds the same)
Steps
1. Read the STL, mm -> m, weld the vertices (0.1 mm), drop the degenerate triangles, split into connected parts.
2. Terrain: the largest part (a 2 m grid with holes under the buildings). The holes are filled in the file by
   horizontal patches at ground level (the floors of the buildings), each twice (facing up and down): every horizontal
   face of the other parts within FLOOR_DZ of the terrain is a floor; the ones facing up join the terrain, the ones
   facing down are dropped (two coincident opposite surfaces).
3. Buildings: the rest (14 buildings, roof structures). The winding is made consistent in every part and turned so
   that the highest horizontal faces (the roofs) face up; flat normals in the XML.
4. Frame: the minimum area rectangle of the terrain, long side along x, origin at its lower left corner, z = 0 at the
   lowest terrain point. A rotation about z and a shift: distances and angles do not change.
5. Windows: as in the rural scene (src/scene/build_rural.py), the panes are recessed 1 to 6 cm into the walls: the
   planes behind a wall are found, the rectangular patches on them (at least 0.5 x 0.5 m, 0.5 m above the foot of the
   building) become glass, each pane rebuilt as 2 triangles with its recess. Mostly the south building (about 40 panes).
6. Export: terrain_ground (ground_material), buildings_concrete (concrete), windows_glass (glass), scene.xml, terrain
   grid at 1 m.
Flight area: that rectangle. Sources: uniform in the free area (terrain outline pulled in by EDGE_MARGIN, minus the
building footprints grown by BUILDING_MARGIN), seed SOURCE_SEED, heights uniform in [H_MIN, H_MAX] (seed SOURCE_SEED + 1).

    python -m src.scene.build_urbandlr [--force]
"""
import argparse
from pathlib import Path

import numpy as np

from src.common.config import SOURCE_SEED, H_MIN, H_MAX
from src.scene.meshio import read_ply, write_ply, write_xml, done
from src.scene.build_rural import _rectangle, height_grid, window_planes, find_windows, rebuild_windows

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "DLR_Geom_3.stl"
OUT = ROOT / "scenes" / "urbandlr"
SCALE = 1e-3                      # STL units (mm) -> metres
WELD = 4                          # decimals of the vertex weld [m]: 0.1 mm
FLOOR_DZ = 1.0                    # horizontal faces within this of the terrain are floors (ground) [m]
BUILDING_MARGIN = 1.0             # sources at least 1 m from the buildings
EDGE_MARGIN = 0.5                 # and 0.5 m inside the terrain edge


def load_parts():
    import trimesh
    m = trimesh.load(RAW, process=False)
    m.apply_scale(SCALE)
    m.merge_vertices(digits_vertex=WELD)
    m.update_faces(m.nondegenerate_faces())
    m.remove_unreferenced_vertices()
    parts = m.split(only_watertight=False)
    print(f"  {len(m.vertices)} vertices, {len(m.faces)} triangles, {len(parts)} connected parts")
    return parts


def orient(p):
    """Consistent winding, roofs facing up."""
    import trimesh
    trimesh.repair.fix_winding(p)
    n, c = p.face_normals, p.triangles_center
    top = (np.abs(n[:, 2]) > 0.9) & (c[:, 2] > p.bounds[1, 2] - 0.25 * np.ptp(p.bounds[:, 2]))
    if top.any() and np.sum(p.area_faces[top] * np.sign(n[top, 2])) < 0:
        p.invert()
    return p


def build(force=False):
    if done(OUT, force):
        return OUT
    from scipy.interpolate import LinearNDInterpolator
    import trimesh
    parts = load_parts()
    ter = max(parts, key=lambda p: p.extents[0] * p.extents[1])
    zt = LinearNDInterpolator(ter.vertices[:, :2], ter.vertices[:, 2])
    ground, bld, n_drop = [ter], [], 0
    for p in parts:
        if p is ter:
            continue
        n, c = p.face_normals, p.triangles_center
        floor = (np.abs(n[:, 2]) > 0.9) & (np.abs(c[:, 2] - zt(c[:, :2])) < FLOOR_DZ)
        n_drop += int((floor & (n[:, 2] < 0)).sum())
        if (floor & (n[:, 2] > 0)).any():
            ground.append(trimesh.Trimesh(p.vertices, p.faces[floor & (n[:, 2] > 0)], process=False))
        if (~floor).any():
            q = trimesh.Trimesh(p.vertices, p.faces[~floor], process=False)
            q.remove_unreferenced_vertices()
            bld.append(orient(q))
    G = trimesh.util.concatenate(ground)
    G.merge_vertices(digits_vertex=WELD)
    B = trimesh.util.concatenate(bld)
    print(f"  terrain {len(ter.faces)} + {len(G.faces) - len(ter.faces)} ground patches ({n_drop} downward copies dropped)"
          f" | {len(bld)} building parts, {len(B.faces)} triangles")
    G.remove_unreferenced_vertices()

    # frame of the scene: terrain rectangle along x, origin at its lower left corner, z0 at the lowest terrain point
    u, v, (a0, a1), (b0, b1), _ = _rectangle(ter.vertices[:, :2])
    z0 = ter.vertices[:, 2].min()

    def to_scene(P):
        q = np.c_[P[:, :2] @ u - a0, P[:, :2] @ v - b0, P[:, 2] - z0]
        return q
    tv, bv = to_scene(G.vertices), to_scene(B.vertices)
    bf = np.asarray(B.faces, np.int64)
    w = find_windows(bv, bf, window_planes(bv, bf))
    bv, bf, w = rebuild_windows(bv, bf, w)
    print(f"  frame: terrain rectangle {a1 - a0:.1f} x {b1 - b0:.1f} m, turned by {-np.degrees(np.arctan2(u[1], u[0])):.2f} deg, "
          f"z0 {z0:.2f} m | buildings up to {bv[:, 2].max():.1f} m")
    write_ply(OUT / "meshes" / "terrain_ground.ply", tv, G.faces)
    for sid, ff in (("buildings_concrete", bf[~w]), ("windows_glass", bf[w])):
        used, inv = np.unique(ff, return_inverse=True)
        write_ply(OUT / "meshes" / f"{sid}.ply", bv[used], inv.reshape(-1, 3))
    print(f"  windows: {w.sum() // 2} panes, {w.sum()} glass triangles")
    write_xml(OUT, [("buildings_concrete", "buildings_material", True), ("windows_glass", "glass_material", True),
                    ("terrain_ground", "ground_material")],
              materials=["buildings_material", "glass_material", "ground_material"])
    Vt, _ = read_ply(OUT / "meshes" / "terrain_ground.ply")
    np.savez(OUT / "terrain_grid.npz", **height_grid(Vt))
    print(f"urbandlr -> {OUT}")
    return OUT


def area():
    Vt, _ = read_ply(OUT / "meshes" / "terrain_ground.ply")
    u, v, (a0, a1), (b0, b1), _ = _rectangle(Vt[:, :2])
    return dict(o=a0 * u + b0 * v, u=u, v=v, Lu=a1 - a0, Lv=b1 - b0)


def footprint():
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    Vb, Fb = read_ply(OUT / "meshes" / "buildings_concrete.ply")
    Vw, Fw = read_ply(OUT / "meshes" / "windows_glass.ply")
    tri = np.vstack([Vb[Fb], Vw[Fw]])[:, :, :2]
    cr = np.abs((tri[:, 1, 0] - tri[:, 0, 0]) * (tri[:, 2, 1] - tri[:, 0, 1])
                - (tri[:, 1, 1] - tri[:, 0, 1]) * (tri[:, 2, 0] - tri[:, 0, 0]))
    return unary_union([Polygon(t) for t in tri[cr > 1e-6]]).buffer(0)


def outline():
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    Vt, Ft = read_ply(OUT / "meshes" / "terrain_ground.ply")
    return unary_union([Polygon(t) for t in Vt[Ft][:, :, :2]]).buffer(0)


def sources(density):
    from shapely.geometry import Point
    from shapely.prepared import prep
    free = outline().buffer(-EDGE_MARGIN).difference(footprint().buffer(BUILDING_MARGIN))
    n = int(round(density * free.area))
    rng = np.random.default_rng(SOURCE_SEED)
    pf = prep(free)
    lo, hi = np.array(free.bounds[:2]), np.array(free.bounds[2:])
    xy = []
    while len(xy) < n:
        c = lo + rng.random(2) * (hi - lo)
        if pf.contains(Point(c)):
            xy.append(c)
    return np.array(xy), np.random.default_rng(SOURCE_SEED + 1).uniform(H_MIN, H_MAX, n)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    build(ap.parse_args().force)
