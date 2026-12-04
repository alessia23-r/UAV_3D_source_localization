"""
Rural scene (scenario 2): the DLR building with its terrain, from the geometry delivered as a Fusion OBJ.

Raw data (data/raw/, not in git, see README):
    dlr_site_v4.obj       Fusion export of the DLR building and its terrain, in centimetres, two groups (terrain, buildings)
Steps (the build of scene_v4 of the first version of the thesis, Python only, no Blender)
1. Read the OBJ; groups with "terrain" in the name go to the terrain, with "build" to the buildings. cm -> m.
2. Frame: the terrain is a rectangle rotated in the Fusion axes (not georeferenced): it is turned so that its long side
   lies along x, origin at its lower left corner (terrain x 0..180, y 0..107 m), z = 0 at the lowest terrain point.
3. Terrain: resampled on a regular grid of step STEP (2 m), heights interpolated linearly from the delivered vertices;
   the grid triangles crossing the rectangle edge are cut along it, the ones outside removed.
4. Buildings: duplicate vertices merged, then lossless simplification (pyfqmr): the dense tessellation of flat walls and
   roofs goes, every edge (recessed windows included) stays. The surface is printed before and after as a check.
5. Windows: the panes are recessed about 2 cm into the walls. Their planes are found on the dense mesh, the triangles of
   the simplified mesh lying on them form the glass mesh (rectangular patches only, at least 0.5 m above the foot of
   the building), each pane rebuilt as 2 triangles with its recess.
   Then every building edge longer than REFINE (10 m) is split (midpoints shared by the neighbour triangles, window
   panes untouched), so that no wall triangle is longer than 10 m.
6. Export: buildings_concrete, windows_glass (flat normals), terrain_ground, scene.xml; terrain grid at 1 m sampled on
   the terrain mesh (linear, nearest outside), for the ground height under sources and waypoints.
Flight area: the minimum area rectangle of the terrain, long side along u. Sources: uniform in the free area (terrain
pulled in by EDGE_MARGIN, minus the building footprint grown by BUILDING_MARGIN), seed SOURCE_SEED, heights uniform in
[H_MIN, H_MAX] (seed SOURCE_SEED + 1), as the first version of the thesis.
Output scenes/rural/. Against the scene of the first version (scenes/scenario2): terrain, windows and terrain grid
identical, building with the same surface but another triangulation of its flat walls (the old one came from a
version of the builder that was never committed).

    python -m src.scene.build_rural [--force]
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
from scipy.spatial import ConvexHull
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from src.common.config import SOURCE_SEED, H_MIN, H_MAX
from src.scene.meshio import read_ply, write_ply, write_xml, done

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "dlr_site_v4.obj"
OUT = ROOT / "scenes" / "rural"
STEP = 2.0                        # terrain grid of the mesh [m]
GRID_STEP = 1.0                   # terrain height grid for the layout [m]
SCALE = 0.01                      # OBJ units (cm) -> metres
BUILDING_MARGIN = 1.0             # sources at least 1 m from the building
EDGE_MARGIN = 0.5                 # and 0.5 m inside the terrain edge
REFINE = 10.0                     # building edges longer than this are split [m] (scene_v4 --refine=10)


def read_obj(path):
    """Return all vertices (N x 3) and the triangle index arrays of the terrain and building groups."""
    verts, faces = [], {"terrain": [], "buildings": []}
    target = None
    with open(path, "r") as f:
        for line in f:
            c = line[:2]
            if c == "v ":
                verts.append(line[2:].split())
            elif c == "f ":
                if target is not None:
                    idx = [int(t.split("/")[0]) for t in line[2:].split()]
                    for k in range(1, len(idx) - 1):          # fan triangulation, polygons are rare
                        faces[target].append((idx[0], idx[k], idx[k + 1]))
            elif c == "g " or c == "o ":
                name = line[2:].lower()
                target = "terrain" if "terrain" in name else "buildings" if "build" in name else None
                if target is None:
                    print(f"  group ignored: {line.strip()}")
    V = np.asarray(verts, dtype=float)
    F = {k: np.asarray(v, dtype=np.int64) - 1 for k, v in faces.items()}   # OBJ is 1-based
    return V, F


def compact(V, F, decimals=4, merge=True):
    """Keep only used vertices and, if merge, merge duplicates (rounded to 0.1 mm). After the
    simplification and the refinement merge must be off: very short edges would collapse."""
    used, inv = np.unique(F, return_inverse=True)
    Vu = V[used]
    if not merge:
        return Vu, inv.reshape(F.shape)
    _, first, inv2 = np.unique(np.round(Vu, decimals), axis=0, return_index=True, return_inverse=True)
    Fn = inv2.ravel()[inv.reshape(F.shape)]
    Vn = Vu[first]
    Fn = Fn[(Fn[:, 0] != Fn[:, 1]) & (Fn[:, 1] != Fn[:, 2]) & (Fn[:, 0] != Fn[:, 2])]   # drop degenerate
    return Vn, Fn


def scene_transform(V, F):
    """Frame of scene_v4 (V already in metres): the terrain of the model is a rectangle rotated by
    ~59.5 deg in the Fusion axes, which are not georeferenced. It is turned so that its long side
    lies along x and its short side along y, with the origin at its lower left corner (terrain
    x 0..180, y 0..107); z = 0 at the lowest terrain point. A pure rotation about z plus a shift:
    distances and angles do not change.
    Returns (R, c, z0) with  scene = R @ (p - c) - [0, 0, z0]  (c = lower left corner)."""
    Vt = V[np.unique(F["terrain"])]
    o, u, v, Lu, Lv = min_area_rect(Vt[:, :2])
    centre = o + 0.5 * (Lu * u + Lv * v)
    if Lv > Lu:                                   # x along the long side
        u, v = v, -u
        Lu, Lv = Lv, Lu
    if u[0] < 0:                                  # keep the turn below 90 deg
        u, v = -u, -v
    R = np.eye(3)
    R[0, :2], R[1, :2] = u, v
    # origin at the lower left corner of the rectangle: c = centre - (Lu/2) u - (Lv/2) v
    c = np.r_[centre - 0.5 * Lu * u - 0.5 * Lv * v, 0.0]
    z0 = Vt[:, 2].min()
    return R, c, z0


def to_scene_frame(V, F, verbose=True):
    R, c, z0 = scene_transform(V, F)
    out = (V - c) @ R.T
    out[:, 2] -= z0
    if verbose:
        ang = np.degrees(np.arctan2(R[0, 1], R[0, 0]))
        print(f"  frame: origin at the rectangle corner {np.round(c[:2], 3)} m, rotated by {-ang:.2f} deg, z0 {z0:.3f} m")
    return out


def min_area_rect(xy):
    """Minimum-area rectangle around the points: (origin, unit axis u, unit axis v, length u, length v)."""
    h = ConvexHull(xy)
    P = xy[h.vertices]
    best = None
    for k in range(len(P)):
        e = P[(k + 1) % len(P)] - P[k]
        u = e / np.linalg.norm(e)
        v = np.array([-u[1], u[0]])
        a, b = P @ u, P @ v
        area = (a.max() - a.min()) * (b.max() - b.min())
        if best is None or area < best[0]:
            best = (area, u, v, a.min(), a.max(), b.min(), b.max())
    _, u, v, a0, a1, b0, b1 = best
    return a0 * u + b0 * v, u, v, a1 - a0, b1 - b0


def clip_poly(P, n, c):
    """Sutherland-Hodgman: keep the part of polygon P (k x 2) with n . p <= c."""
    out = []
    for k in range(len(P)):
        A, B = P[k], P[(k + 1) % len(P)]
        ia, ib = n @ A <= c, n @ B <= c
        if ia:
            out.append(A)
        if ia != ib:
            t = (c - n @ A) / (n @ (B - A))
            out.append(A + t * (B - A))
    return np.array(out)


def terrain_grid(Vt, step, inset=0.05):
    """Same terrain as before: a regular grid of step `step` on the x-y axes with heights
    interpolated from the original terrain vertices. The only difference is the border: the
    delivered terrain is a rotated rectangle, so the grid triangles that cross its edge are cut
    along the edge (pulled in by `inset` m) and the triangles fully outside are removed."""
    o, u, v, Lu, Lv = min_area_rect(Vt[:, :2])
    print(f"  terrain outline: {Lu:.2f} x {Lv:.2f} m, rotated {np.degrees(np.arctan2(u[1], u[0])):.2f} deg")
    # outline as 4 half-planes n . p <= c
    planes = [(-u, -(o @ u) - inset), (u, o @ u + Lu - inset),
              (-v, -(o @ v) - inset), (v, o @ v + Lv - inset)]
    interp = LinearNDInterpolator(Vt[:, :2], Vt[:, 2])
    nearest = NearestNDInterpolator(Vt[:, :2], Vt[:, 2])

    x = np.arange(np.floor(Vt[:, 0].min() / step) * step, Vt[:, 0].max() + step, step)
    y = np.arange(np.floor(Vt[:, 1].min() / step) * step, Vt[:, 1].max() + step, step)
    X, Y = np.meshgrid(x, y)
    ny, nx = X.shape
    J, I = np.meshgrid(np.arange(ny - 1), np.arange(nx - 1), indexing="ij")
    v0 = (J * nx + I).ravel()
    tris = np.concatenate([np.stack([v0, v0 + 1, v0 + nx], 1),         # counter-clockwise: normal +z
                           np.stack([v0 + 1, v0 + nx + 1, v0 + nx], 1)])
    XY = np.column_stack([X.ravel(), Y.ravel()])
    inside = np.all([XY @ n <= c for n, c in planes], axis=0)

    full = tris[inside[tris].all(1)]                     # untouched triangles
    border = tris[inside[tris].any(1) & ~inside[tris].all(1)]
    pts, faces = [XY], [full]
    nxt = len(XY)
    for t in border:                                     # cut the border triangles along the outline
        P = XY[t]
        for n, c in planes:
            if len(P):
                P = clip_poly(P, n, c)
        if len(P) < 3:
            continue
        pts.append(P)
        faces.append(np.array([[nxt, nxt + k, nxt + k + 1] for k in range(1, len(P) - 1)]))
        nxt += len(P)
    XY = np.vstack(pts)
    F = np.vstack(faces)
    Z = interp(XY)
    bad = ~np.isfinite(Z)
    Z[bad] = nearest(XY[bad])
    used, inv = np.unique(F, return_inverse=True)
    return np.column_stack([XY, Z])[used], inv.reshape(-1, 3)


def simplify_lossless(V, F):
    """Quadric edge collapse in lossless mode (pyfqmr): only collapses that do not change the surface
    are performed, so flat walls and roofs lose their dense tessellation while every edge of the
    geometry, recessed windows included, stays where it is."""
    try:
        import pyfqmr
    except ImportError:
        sys.exit("pyfqmr missing: pip install -r requirements.txt")
    s = pyfqmr.Simplify()
    s.setMesh(V, F)
    s.simplify_mesh_lossless(verbose=False, epsilon=1e-6, max_iterations=200)
    v, f, _ = s.getMesh()
    v, f = np.asarray(v, float), np.asarray(f, np.int64)
    area2 = np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1)
    return v, f[area2 > 1e-9]                  # drop the zero-area slivers left by the collapses


def tri_normals(V, F):
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    a = np.linalg.norm(n, axis=1) / 2
    ok = a > 1e-9
    n[ok] /= 2 * a[ok, None]
    return n, a, ok


def window_planes(V, F, rmin=0.008, rmax=0.06, gap=0.10):
    """Plane table of the vertical walls, built on the DENSE mesh (small regular triangles, clean
    normals). Windows in the delivered model are flat panes recessed about 2 cm into the wall.
    Vertical triangles are grouped into planes (normal to 3 decimals, offset to 1 mm); planes with
    the same normal are split into walls wherever the offset jumps by more than `gap`; inside each
    wall the plane with the largest area is the wall face and the planes rmin..rmax m behind it are
    window panes. Returns plane normals N, offsets D, areas A and the window flag W."""
    n, a, ok = tri_normals(V, F)
    idx = np.flatnonzero(ok & (np.abs(n[:, 2]) < 0.05))
    d = (n[idx] * V[F[idx, 0]]).sum(1)
    key = np.c_[np.round(n[idx], 3), np.round(d, 3)]
    u, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.ravel()
    A = np.bincount(inv, a[idx])
    N = np.stack([np.bincount(inv, a[idx] * n[idx, k]) for k in range(3)], 1)
    N /= np.linalg.norm(N, axis=1, keepdims=True)
    D = np.bincount(inv, a[idx] * d) / A
    W = np.zeros(len(u), bool)
    _, g = np.unique(u[:, :3], axis=0, return_inverse=True)
    g = g.ravel()
    for c in np.unique(g):
        m = np.flatnonzero(g == c)
        m = m[np.argsort(D[m])]
        for wall in np.split(m, np.flatnonzero(np.diff(D[m]) > gap) + 1):
            r = D[wall][A[wall].argmax()] - D[wall]
            W[wall[(r > rmin) & (r < rmax)]] = True
    return N, D, A, W


def find_windows(V, F, planes, tol=0.004, min_side=0.5, min_area=0.5, min_sill=0.5, min_fill=0.95):
    """Label the triangles of the SIMPLIFIED mesh. The lossless simplification leaves long thin
    triangles whose own normal is too noisy to decide the plane, so each vertical triangle is
    assigned to the plane of the table that contains all three of its vertices (within `tol` m).
    Window triangles are then joined into connected patches, and a patch is kept as a window only
    if it looks like one: width and height of at least `min_side` m, area of at least `min_area`
    m2, its lower edge at least `min_sill` m above the foot of the building around it, and it must
    be a rectangle (its area at least `min_fill` of its bounding rectangle on the wall). This drops
    thin strips along wall edges and on narrow walls, recesses next to the ground, and irregular
    patches that are only small steps in the wall surface of the model."""
    N, D, _, W = planes
    n, a, ok = tri_normals(V, F)
    win = np.zeros(len(F), bool)
    idx = np.flatnonzero(ok & (np.abs(n[:, 2]) < 0.05))
    for s in range(0, len(idx), 20000):
        i = idx[s:s + 20000]
        dist = np.abs(np.einsum("mkj,pj->mpk", V[F[i]], N) - D[None, :, None]).max(2)
        dist[(n[i] @ N.T) < 0.995] = np.inf
        best = dist.argmin(1)
        hit = dist[np.arange(len(i)), best] < tol
        win[i[hit]] = W[best[hit]]
    # connected patches (triangles sharing an edge)
    wi = np.flatnonzero(win)
    e = np.sort(np.concatenate([F[wi][:, [0, 1]], F[wi][:, [1, 2]], F[wi][:, [2, 0]]]), 1)
    owner = np.tile(np.arange(len(wi)), 3)
    _, ek = np.unique(e, axis=0, return_inverse=True)
    ek = ek.ravel()
    o = np.argsort(ek)
    same = np.flatnonzero(ek[o][1:] == ek[o][:-1])
    G = coo_matrix((np.ones(len(same)), (owner[o][same], owner[o][same + 1])), shape=(len(wi), len(wi)))
    npatch, lab = connected_components(G, directed=False)
    kept = 0
    for p in range(npatch):
        t = wi[lab == p]
        nh = n[t].mean(0)
        th = np.array([-nh[1], nh[0], 0.0]) / np.linalg.norm(nh[:2])   # horizontal direction on the wall
        P = V[F[t]].reshape(-1, 3)
        lo, hi = P[:, :2].min(0) - 1.0, P[:, :2].max(0) + 1.0
        near = np.all((V[:, :2] >= lo) & (V[:, :2] <= hi), axis=1)
        sill = P[:, 2].min() - V[near, 2].min()
        tv_ = np.cross(nh / np.linalg.norm(nh), th)                     # up direction on the wall
        fill = a[t].sum() / max(np.ptp(P @ th) * np.ptp(P @ tv_), 1e-9)
        if (np.ptp(P @ th) < min_side or np.ptp(P[:, 2]) < min_side
                or a[t].sum() < min_area or sill < min_sill or fill < min_fill):
            win[t] = False
        else:
            kept += 1
    print(f"  window patches: {kept} kept, {npatch - kept} dropped")
    return win


def rebuild_windows(V, F, win, tol=1e-3):
    """Each window pane becomes exactly 2 triangles, its recess (the 4 thin side faces between
    the pane and the wall) is rebuilt from the pane corners. The wall vertices along the rim of
    the recess are kept in the side faces, so the walls around stay connected without gaps.
    A window that is not a clean rectangle is left as it is."""
    n, a, _ = tri_normals(V, F)
    wi = np.flatnonzero(win)
    # window patches
    e = np.sort(np.concatenate([F[wi][:, [0, 1]], F[wi][:, [1, 2]], F[wi][:, [2, 0]]]), 1)
    owner = np.tile(np.arange(len(wi)), 3)
    _, ek = np.unique(e, axis=0, return_inverse=True)
    ek = ek.ravel()
    o = np.argsort(ek)
    same = np.flatnonzero(ek[o][1:] == ek[o][:-1])
    G = coo_matrix((np.ones(len(same)), (owner[o][same], owner[o][same + 1])), shape=(len(wi), len(wi)))
    npatch, lab = connected_components(G, directed=False)
    cen = V[F].mean(1)
    remove = np.zeros(len(F), bool)
    newV, newF, newW = [], [], []
    nxt = len(V)
    done = 0
    for p in range(npatch):
        t = wi[lab == p]
        nw = (n[t] * a[t, None]).sum(0)
        nw /= np.linalg.norm(nw)
        e1 = np.array([-nw[1], nw[0], 0.0])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(nw, e1)                                   # up along the wall
        o0 = V[F[t[0], 0]]
        ids = np.unique(F[t])
        uv = np.c_[(V[ids] - o0) @ e1, (V[ids] - o0) @ e2]
        lo, hi = uv.min(0), uv.max(0)
        # clean rectangle: every vertex on the outline or inside, and area = width x height
        if abs(a[t].sum() - np.prod(hi - lo)) > 1e-3 * np.prod(hi - lo):
            continue
        d0 = ((V[ids] - o0) @ nw).mean()
        # concrete faces of the recess: perpendicular to the pane, between pane and wall,
        # inside the rectangle outline
        c = cen - o0
        cu, cv_, cd = c @ e1, c @ e2, c @ nw - d0
        side = (~win) & (np.abs(n @ nw) < 0.05) & (cd > -tol) & (cd < 0.08) & \
               (cu > lo[0] - tol) & (cu < hi[0] + tol) & (cv_ > lo[1] - tol) & (cv_ < hi[1] + tol)
        sides = np.flatnonzero(side)
        if len(sides) == 0:
            continue
        sid = np.unique(F[sides])
        depth = ((V[sid] - o0) @ nw - d0)
        if depth.max() < 0.005:
            continue
        # wall-side vertices of the recess = vertices of the side faces still used by the wall
        keep_mask = np.ones(len(F), bool)
        keep_mask[sides] = False
        keep_mask[t] = False
        rim = np.intersect1d(sid, np.unique(F[keep_mask]))
        rim = rim[((V[rim] - o0) @ nw - d0) > 0.005]
        ruv = np.c_[(V[rim] - o0) @ e1, (V[rim] - o0) @ e2]
        # 4 pane corners (new vertices) and 4 rim corners
        corners_uv = np.array([[lo[0], lo[1]], [hi[0], lo[1]], [hi[0], hi[1]], [lo[0], hi[1]]])
        pane = o0 + d0 * nw + corners_uv[:, :1] * e1 + corners_uv[:, 1:] * e2
        pid = np.arange(nxt, nxt + 4)
        nxt += 4
        newV.append(pane)
        newF.append(np.array([[pid[0], pid[1], pid[2]], [pid[0], pid[2], pid[3]]]))
        newW += [True, True]
        # 4 side faces: pane edge (2 corners) + all rim vertices on that edge, as a fan
        for k in range(4):
            A, B = corners_uv[k], corners_uv[(k + 1) % 4]
            dirv = (B - A) / np.linalg.norm(B - A)
            nrm = np.array([-dirv[1], dirv[0]])
            on = np.abs((ruv - A) @ nrm) < 2 * tol
            s_ = (ruv[on] - A) @ dirv
            chain = rim[on][np.argsort(s_)]                     # from A to B on the wall side
            # quad pane A -> pane B -> rim B ... rim A ; normals point into the recess opening
            poly = [pid[k], pid[(k + 1) % 4]] + list(chain[::-1])
            want = nrm[0] * e1 + nrm[1] * e2                     # side faces look into the recess
            Vx = np.vstack([V] + newV)
            for m in range(1, len(poly) - 1):
                tri = [poly[0], poly[m], poly[m + 1]]
                fn = np.cross(Vx[tri[1]] - Vx[tri[0]], Vx[tri[2]] - Vx[tri[0]])
                if fn @ want < 0:
                    tri = [tri[0], tri[2], tri[1]]
                newF.append(np.array([tri]))
                newW.append(False)
        remove[t] = True
        remove[sides] = True
        done += 1
    print(f"  windows rebuilt as 2 triangles: {done} of {npatch}")
    if not done:
        return V, F, win
    V2 = np.vstack([V] + newV)
    F2 = np.vstack([F[~remove]] + newF)
    W2 = np.r_[win[~remove], np.array(newW)]
    # side faces orientation: make every new side face point away from the building interior,
    # i.e. like the concrete faces they replaced (checked against the local wall normal)
    return V2, F2, W2


def refine(V, F, h, frozen):
    """Edge refinement: in each pass every edge longer than h is split at its midpoint, and each
    triangle is subdivided according to how many of its edges were split (1 -> 2 triangles,
    2 -> 3, 3 -> 4). The midpoint of an edge is shared by the two triangles on its sides, so the
    mesh stays closed. Triangles flagged in `frozen` (the window panes) are never touched, and
    their edges are never split. Returns the new mesh and, for every new triangle, the index of
    the original triangle it comes from."""
    V = np.asarray(V, float)
    F = np.asarray(F, np.int64)
    parent = np.arange(len(F))
    fr = np.asarray(frozen, bool)
    for it in range(30):
        E = np.stack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], 1)          # (T, 3, 2)
        key = np.sort(E, 2).reshape(-1, 2)
        uk, inv = np.unique(key, axis=0, return_inverse=True)
        inv = inv.reshape(-1, 3)
        long_ = np.linalg.norm(V[uk[:, 0]] - V[uk[:, 1]], axis=1) > h
        prot = np.zeros(len(uk), bool)
        prot[inv[fr].ravel()] = True
        mark_u = long_ & ~prot
        if not mark_u.any():
            break
        mid_id = np.full(len(uk), -1)
        mid_id[mark_u] = len(V) + np.arange(mark_u.sum())
        V = np.vstack([V, (V[uk[mark_u, 0]] + V[uk[mark_u, 1]]) / 2])
        M = mark_u[inv]                                                     # (T, 3)
        Mid = mid_id[inv]
        cnt = M.sum(1)
        out_F, out_p, out_fr = [F[cnt == 0]], [parent[cnt == 0]], [fr[cnt == 0]]
        T = np.arange(len(F))
        # one edge marked: rotate so it is edge 0
        sel = T[cnt == 1]
        k = M[sel].argmax(1)
        v0, v1, v2 = F[sel, k], F[sel, (k + 1) % 3], F[sel, (k + 2) % 3]
        m0 = Mid[sel, k]
        out_F += [np.c_[v0, m0, v2], np.c_[m0, v1, v2]]
        out_p += [parent[sel]] * 2
        out_fr += [fr[sel]] * 2
        # two edges marked: rotate so the unmarked one is edge 2
        sel = T[cnt == 2]
        k = ((~M[sel]).argmax(1) + 1) % 3
        v0, v1, v2 = F[sel, k], F[sel, (k + 1) % 3], F[sel, (k + 2) % 3]
        m0, m1 = Mid[sel, k], Mid[sel, (k + 1) % 3]
        out_F += [np.c_[m0, v1, m1], np.c_[v0, m0, m1], np.c_[v0, m1, v2]]
        out_p += [parent[sel]] * 3
        out_fr += [fr[sel]] * 3
        # three edges marked: regular split in 4
        sel = T[cnt == 3]
        v0, v1, v2 = F[sel, 0], F[sel, 1], F[sel, 2]
        m0, m1, m2 = Mid[sel, 0], Mid[sel, 1], Mid[sel, 2]
        out_F += [np.c_[v0, m0, m2], np.c_[m0, v1, m1], np.c_[m2, m1, v2], np.c_[m0, m1, m2]]
        out_p += [parent[sel]] * 4
        out_fr += [fr[sel]] * 4
        F = np.vstack(out_F)
        parent = np.concatenate(out_p)
        fr = np.concatenate(out_fr)
    return V, F, parent


def mesh_area(V, F):
    return 0.5 * np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1).sum()

def height_grid(Vt):
    """Terrain height on a regular GRID_STEP grid, linear on the terrain mesh, nearest value outside."""
    lin, near = LinearNDInterpolator(Vt[:, :2], Vt[:, 2]), NearestNDInterpolator(Vt[:, :2], Vt[:, 2])
    xs = np.arange(np.floor(Vt[:, 0].min()), np.ceil(Vt[:, 0].max()) + GRID_STEP, GRID_STEP)
    ys = np.arange(np.floor(Vt[:, 1].min()), np.ceil(Vt[:, 1].max()) + GRID_STEP, GRID_STEP)
    X, Y = np.meshgrid(xs, ys)
    Z = lin(X, Y)
    bad = ~np.isfinite(Z)
    Z[bad] = near(X[bad], Y[bad])
    return dict(x0=float(xs[0]), y0=float(ys[0]), step=float(GRID_STEP), Z=Z.astype(np.float32))


def build(force=False):
    if done(OUT, force):
        return OUT
    t0 = time.time()
    print(f"reading {RAW}")
    V, F = read_obj(RAW)
    print(f"  {len(V)} vertices, terrain {len(F['terrain'])} tri, buildings {len(F['buildings'])} tri "
          f"({time.time() - t0:.0f} s)")
    V = V * SCALE
    # the building is processed in the unrotated model axes (centred, z0 at the lowest terrain point): the lossless
    # simplification is sensitive to the floating point layout of the coordinates and stays exact there; it is
    # turned into the scene frame at the end. The terrain grid is built directly in the scene frame.
    R, c, z0 = scene_transform(V, F)
    VS = to_scene_frame(V, F)
    Vt0 = V[np.unique(F["terrain"])]
    shiftA = np.array([(Vt0[:, 0].min() + Vt0[:, 0].max()) / 2, (Vt0[:, 1].min() + Vt0[:, 1].max()) / 2, z0])
    V = V - shiftA

    def a_to_scene(P):
        out = (P + shiftA - c) @ R.T
        out[:, 2] -= z0
        return out

    tv, tf = terrain_grid(VS[np.unique(F["terrain"])], STEP)
    tv, tf = compact(tv, tf)
    bv, bf = compact(V, F["buildings"])
    planes = window_planes(bv, bf)
    n0, a0 = len(bf), mesh_area(bv, bf)
    bv, bf = simplify_lossless(bv, bf)
    a1 = mesh_area(bv, bf)
    print(f"  buildings simplified: {n0} -> {len(bf)} tri | surface {a0:.2f} -> {a1:.2f} m2 "
          f"({100 * (a1 - a0) / a0:+.3f} %)")
    w = find_windows(bv, bf, planes)
    bv, bf, w = rebuild_windows(bv, bf, w)
    print(f"  windows: {w.sum()} tri, {mesh_area(bv, bf[w]):.1f} m2 of glass")
    n0 = len(bf)
    bv, bf, parent = refine(bv, bf, REFINE, w)            # long thin wall triangles split, window panes untouched
    w = w[parent]
    print(f"  refinement (edges <= {REFINE:g} m): {n0} -> {len(bf)} tri")
    bv = a_to_scene(bv)
    wv, wf = compact(bv, bf[w], merge=False)
    cv, cf = compact(bv, bf[~w], merge=False)
    for sid, vv, ff in (("buildings_concrete", cv, cf), ("windows_glass", wv, wf), ("terrain_ground", tv, tf)):
        write_ply(OUT / "meshes" / f"{sid}.ply", vv, ff)
        print(f"  {sid}: {len(vv)} verts, {len(ff)} tri")
    write_xml(OUT, [("buildings_concrete", "buildings_material", True), ("windows_glass", "glass_material", True),
                    ("terrain_ground", "ground_material")],
              materials=["buildings_material", "glass_material", "ground_material"])
    Vt = tv.astype(np.float32).astype(float)                # the grid is read on the mesh as written
    np.savez(OUT / "terrain_grid.npz", **height_grid(Vt))
    print(f"rural -> {OUT}  ({time.time() - t0:.0f} s)")
    return OUT


def _rectangle(xy):
    """Minimum area rectangle of the terrain: long axis u (towards +x), v = u turned by +90 deg, extents, outline."""
    from shapely.geometry import Polygon
    P = xy[ConvexHull(xy).vertices]
    best = None
    for k in range(len(P)):
        e = P[(k + 1) % len(P)] - P[k]
        u = e / np.linalg.norm(e)
        v = np.array([-u[1], u[0]])
        a, b = P @ u, P @ v
        ar = np.ptp(a) * np.ptp(b)
        if best is None or ar < best[0]:
            best = (ar, u, v, a.min(), a.max(), b.min(), b.max())
    _, u, v, a0, a1, b0, b1 = best
    if a1 - a0 < b1 - b0:
        u, v = v, u
    if u[0] < 0:
        u = -u
    v = np.array([-u[1], u[0]])
    a, b = P @ u, P @ v
    return u, v, (a.min(), a.max()), (b.min(), b.max()), Polygon(P)


def area():
    Vt, _ = read_ply(OUT / "meshes" / "terrain_ground.ply")
    u, v, (a0, a1), (b0, b1), _ = _rectangle(Vt[:, :2])
    return dict(o=a0 * u + b0 * v, u=u, v=v, Lu=a1 - a0, Lv=b1 - b0)


def footprint():
    """Ground footprint of the building (walls, roofs and windows seen from above), shapely geometry."""
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    Vb, Fb = read_ply(OUT / "meshes" / "buildings_concrete.ply")
    Vw, Fw = read_ply(OUT / "meshes" / "windows_glass.ply")
    tri = np.vstack([Vb[Fb], Vw[Fw]])[:, :, :2]
    cr = np.abs((tri[:, 1, 0] - tri[:, 0, 0]) * (tri[:, 2, 1] - tri[:, 0, 1])
                - (tri[:, 1, 1] - tri[:, 0, 1]) * (tri[:, 2, 0] - tri[:, 0, 0]))
    return unary_union([Polygon(t) for t in tri[cr > 1e-6]]).buffer(0)


def sources(density):
    from shapely.geometry import Point
    from shapely.prepared import prep
    Vt, _ = read_ply(OUT / "meshes" / "terrain_ground.ply")
    terrain = _rectangle(Vt[:, :2])[4]
    free = terrain.buffer(-EDGE_MARGIN).difference(footprint().buffer(BUILDING_MARGIN))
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
