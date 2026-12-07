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
3. Buildings: the rest (12 buildings and a 3 x 3 m tower). The winding is made consistent in every part and turned so
   that the highest horizontal faces (the roofs) face up; flat normals in the XML.
4. Frame: the minimum area rectangle of the terrain, long side along x, origin at its lower left corner, z = 0 at the
   lowest terrain point. A rotation about z and a shift: distances and angles do not change.
5. Windows: the panes are flat rectangles 5 to 20 mm behind the walls. They are found from their shape, whatever the
   depth: a flat vertical rectangle with a narrow horizontal face (sill, head) along its whole lower and upper edge.
   Each one becomes glass, 2 triangles. Some windows are thin solids laid inside a wall that was never cut: the wall
   in front of them is opened (OPEN_WALLS), so that the glass replaces the wall. 110 windows on 4 buildings.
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
from src.scene.meshio import read_ply, write_ply, write_xml, done, footprints
from src.scene.build_rural import _rectangle, height_grid, tri_normals

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "DLR_Geom_3.stl"
OUT = ROOT / "scenes" / "urbandlr"
SCALE = 1e-3                      # STL units (mm) -> metres
WELD = 4                          # decimals of the vertex weld [m]: 0.1 mm
FLOOR_DZ = 1.0                    # horizontal faces within this of the terrain are floors (ground) [m]
BUILDING_MARGIN = 1.0             # sources at least 1 m from the buildings
EDGE_MARGIN = 0.5                 # and 0.5 m inside the terrain edge
DEPTH = 0.07                      # sills, heads and walls within this of the window pane [m]
MIN_SIDE = 0.5                    # smallest side of a window [m]
EDGE_FLIGHT = 1.0                 # the drone stays this far inside the terrain edge [m]
CLEARANCE = 2.0                   # height kept over the roofs, taller buildings are flown around [m]
FLIGHT_MARGIN = 3.0               # distance kept from them [m]
OPEN_WALLS = True                 # cut the wall in front of the panes it covers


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


def narrow(V, F, a):
    """Faces narrower than DEPTH (the sides of the recesses)."""
    T = V[F]
    L = np.linalg.norm(np.roll(T, -1, 1) - T, axis=2).max(1)
    return 2 * a < DEPTH * L


def patches(V, F, n, ok):
    """Label of the connected coplanar patch of every face."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    e = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1)
    owner = np.tile(np.arange(len(F)), 3)
    _, k = np.unique(e, axis=0, return_inverse=True)
    k = k.ravel()
    o = np.argsort(k, kind="stable")
    i, j = owner[o][:-1], owner[o][1:]
    s = (k[o][1:] == k[o][:-1]) & ok[i] & ok[j] & ((n[i] * n[j]).sum(1) > 0.9999)
    s[s] = np.abs(np.einsum("ijk,ik->ij", V[F[j[s]]] - V[F[i[s], :1]], n[i[s]])).max(1) < 2e-3        # same plane
    G = coo_matrix((np.ones(s.sum()), (i[s], j[s])), shape=(len(F), len(F)))
    return connected_components(G, directed=False)[1]


def find_panes(V, F):
    """List of dict(faces, n outward, h along the wall, d, s0, s1, z0, z1), one per pane drawn in the model."""
    from shapely.geometry import Point
    from shapely.ops import unary_union
    from shapely.prepared import prep
    n, a, good = tri_normals(V, F)
    ver = good & (np.abs(n[:, 2]) < 0.05) & (a > 1e-6)
    lab = patches(V, F, n, ver)
    hor = V[F[(np.abs(n[:, 2]) > 0.95) & good & narrow(V, F, a)]]          # sills and heads
    inside = prep(unary_union(footprints(V, F)))
    out = []
    area = np.bincount(lab[ver], a[ver], minlength=lab.max() + 1)
    for p in np.flatnonzero(area > MIN_SIDE ** 2):
        f = np.flatnonzero((lab == p) & ver)
        m = (n[f] * a[f, None]).sum(0) * [1, 1, 0]
        m /= np.linalg.norm(m)
        P = V[F[f]].reshape(-1, 3)
        c = (P.min(0) + P.max(0)) / 2
        if inside.contains(Point(c[:2] + 0.5 * m[:2])) and not inside.contains(Point(c[:2] - 0.5 * m[:2])):
            m = -m                                                         # m points out of the building
        h = np.array([-m[1], m[0], 0.0])
        s0, s1, z0, z1 = (P @ h).min(), (P @ h).max(), P[:, 2].min(), P[:, 2].max()
        if min(s1 - s0, z1 - z0) < MIN_SIDE or area[p] < 0.95 * (s1 - s0) * (z1 - z0):
            continue
        d = (P @ m).mean()
        S, D = hor @ h, hor @ m - d
        near = (np.abs(D).max(1) < DEPTH) & (S.min(1) > s0 - 0.15) & (S.max(1) < s1 + 0.15)
        side, full = [], True
        for z in (z0, z1):
            k = near & (np.abs(hor[:, :, 2] - z).max(1) < 0.02)
            full &= bool(k.any()) and S[k].max() - S[k].min() > 0.95 * (s1 - s0)
            side += list(D[k].ravel())
        if not full or max(side) < -min(side):                             # the recess must open outwards
            continue
        out.append(dict(faces=f, n=m, h=h, d=d, s0=s0, s1=s1, z0=z0, z1=z1))
    return out


def split_at(P, k, c):
    """Cut the convex polygon P (rows s, z) at coordinate k = c: the part below and the part above."""
    lo, hi = [], []
    for p, q in zip(P, np.roll(P, -1, 0)):
        if p[k] <= c:
            lo.append(p)
        if p[k] >= c:
            hi.append(p)
        if (p[k] - c) * (q[k] - c) < 0:
            x = p + (q - p) * (c - p[k]) / (q[k] - p[k])
            lo.append(x)
            hi.append(x)
    return np.array(lo).reshape(-1, P.shape[1]), np.array(hi).reshape(-1, P.shape[1])


def poly_area(P):
    return 0.0 if len(P) < 3 else 0.5 * abs(np.dot(P[:, 0], np.roll(P[:, 1], -1)) - np.dot(P[:, 1], np.roll(P[:, 0], -1)))


def open_wall(V, F, glass, w):
    """Remove from the walls in front of the window w the part that covers it. Returns V, F, glass, covered area."""
    n, a, good = tri_normals(V, F)
    T = V[F]
    S, D, Z = T @ w["h"], T @ w["n"] - w["d"], T[:, :, 2]
    k = np.flatnonzero(good & ~glass & (np.abs(n @ w["n"]) > 0.99) & (S.max(1) > w["s0"]) & (S.min(1) < w["s1"])
                       & (Z.max(1) > w["z0"]) & (Z.min(1) < w["z1"]))
    drop, newV, newF, cut, nv = [], [], [], 0.0, len(V)
    for f in k:
        R = np.c_[S[f], Z[f], T[f]]                                        # s, z and the 3D point, cut together
        rest = []
        for c, lim, up in ((0, w["s0"], 0), (0, w["s1"], 1), (1, w["z0"], 0), (1, w["z1"], 1)):
            lo, hi = split_at(R, c, lim)
            rest.append(hi if up else lo)
            R = lo if up else hi
            if len(R) < 3:
                break
        if poly_area(R) < 1e-3:
            continue
        off = (R[:, 2:] @ w["n"]).mean() - w["d"]
        if not 1e-3 < off < DEPTH:                                         # not a wall just in front of this pane
            continue
        cut += poly_area(R)
        drop.append(f)
        for P in rest:
            if poly_area(P) < 1e-7:
                continue
            newV.append(P[:, 2:])
            for i in range(1, len(P) - 1):
                newF.append([nv, nv + i, nv + i + 1])
            nv += len(P)
    if not drop:
        return V, F, glass, 0.0
    keep = np.ones(len(F), bool)
    keep[drop] = False
    return (np.vstack([V] + newV), np.vstack([F[keep], np.array(newF, np.int64).reshape(-1, 3)]),
            np.r_[glass[keep], np.zeros(len(newF), bool)], cut)


def glaze(V, F):
    """Buildings V, F -> V, F, glass flag per face: every window is one pane of 2 triangles facing out."""
    W = find_panes(V, F)
    W.sort(key=lambda w: -(w["s1"] - w["s0"]) * (w["z1"] - w["z0"]))
    uniq = []
    for w in W:                                                            # the same window drawn twice: keep the larger
        c = w["n"] * w["d"] + w["h"] * (w["s0"] + w["s1"]) / 2 + [0, 0, (w["z0"] + w["z1"]) / 2]
        if not any(abs(c @ u["n"] - u["d"]) < DEPTH and u["s0"] < c @ u["h"] < u["s1"] and u["z0"] < c[2] < u["z1"]
                   for u in uniq):
            uniq.append(w)
    keep = np.ones(len(F), bool)
    for w in W:
        keep[w["faces"]] = False
    P, Q = [], []
    for i, w in enumerate(uniq):
        base = w["n"] * w["d"]
        P += [base + s * w["h"] + [0, 0, z] for s, z in ((w["s0"], w["z0"]), (w["s1"], w["z0"]),
                                                         (w["s1"], w["z1"]), (w["s0"], w["z1"]))]
        Q += [[4 * i, 4 * i + 1, 4 * i + 2], [4 * i, 4 * i + 2, 4 * i + 3]]
    glass = np.r_[np.zeros(keep.sum(), bool), np.ones(len(Q), bool)]
    F = np.vstack([F[keep], np.array(Q, np.int64).reshape(-1, 3) + len(V)])
    V = np.vstack([V, np.array(P).reshape(-1, 3)])
    opened = 0
    for w in uniq if OPEN_WALLS else []:
        V, F, glass, cut = open_wall(V, F, glass, w)
        opened += cut > 0
    print(f"  windows: {len(uniq)} panes ({len(W) - len(uniq)} drawn twice), walls opened in front of {opened}")
    return V, F, glass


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
        dz = np.abs(c[:, 2] - zt(c[:, :2]))
        floor = (np.abs(n[:, 2]) > 0.9) & (dz < FLOOR_DZ)
        floor &= ~((dz > 0.3) & narrow(np.asarray(p.vertices), np.asarray(p.faces), p.area_faces))   # low window sills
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
    bv, bf, w = glaze(bv, bf)
    print(f"  frame: terrain rectangle {a1 - a0:.1f} x {b1 - b0:.1f} m, turned by {-np.degrees(np.arctan2(u[1], u[0])):.2f} deg, "
          f"z0 {z0:.2f} m | buildings up to {bv[:, 2].max():.1f} m")
    write_ply(OUT / "meshes" / "terrain_ground.ply", tv, G.faces)
    for sid, ff in (("buildings_concrete", bf[~w]), ("windows_glass", bf[w])):
        used, inv = np.unique(ff, return_inverse=True)
        write_ply(OUT / "meshes" / f"{sid}.ply", bv[used], inv.reshape(-1, 3))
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


def tall(z):
    """Buildings with a part higher than z (scene frame), each as the smallest rectangle around its whole footprint."""
    from shapely import contains_xy
    from shapely.ops import unary_union
    V, F = read_ply(OUT / "meshes" / "buildings_concrete.ply")
    return unary_union([p.minimum_rotated_rectangle for p in footprints(V, F)
                        if V[contains_xy(p.buffer(0.1), V[:, 0], V[:, 1]), 2].max() > z])


def free_flight(z):
    """Where the drone can fly at height z: over the ground (EDGE_FLIGHT inside its outline) and at least FLIGHT_MARGIN
    from the buildings that come closer than CLEARANCE below the flight or higher (building 6 and the tower)."""
    from shapely.geometry import Polygon
    ground = Polygon(outline().exterior).buffer(-EDGE_FLIGHT, join_style=2).simplify(0.4)      # without its tiny holes
    return ground.difference(tall(z - CLEARANCE).buffer(FLIGHT_MARGIN, join_style=2))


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
