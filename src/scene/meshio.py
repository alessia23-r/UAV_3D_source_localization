"""
Small helpers shared by the scene builders: binary PLY read and write (the format Sionna loads), the Mitsuba XML
with the radio materials of the thesis (28 GHz: ITU concrete, glass, metal, and the custom ground of the system
model, eps_r 10.7492, sigma 7.9972 S/m) the regular terrain grid used to put sources and waypoints on the ground
and the sizes of a scene (buildings, windows).
"""
from pathlib import Path

import numpy as np

MATERIALS = {
    "buildings_material": ("itu", "concrete", (0.75, 0.68, 0.6)),
    "pavement_material": ("itu", "concrete", (0.25, 0.25, 0.27)),
    "metal_material": ("itu", "metal", (0.75, 0.75, 0.8)),
    "glass_material": ("itu", "glass", (0.7, 0.85, 0.9)),
    "ground_material": ("custom", (10.7492, 7.9972), (0.45, 0.5, 0.25)),
}


def read_ply(path):
    """Binary little endian PLY with triangles -> vertices (n, 3) float, faces (m, 3) int."""
    with open(path, "rb") as f:
        assert f.readline().strip() == b"ply"
        nv = nf = None
        line = f.readline()
        while line.strip() != b"end_header":
            p = line.split()
            if p[:2] == [b"element", b"vertex"]:
                nv = int(p[2])
            elif p[:2] == [b"element", b"face"]:
                nf = int(p[2])
            line = f.readline()
        V = np.frombuffer(f.read(12 * nv), "<f4").reshape(nv, 3).astype(float)
        F = np.frombuffer(f.read(13 * nf), dtype=[("n", "u1"), ("i", "<i4", (3,))])
    assert (F["n"] == 3).all(), "only triangles"
    return V, F["i"].astype(np.int64)


def write_ply(path, V, F):
    V, F = np.asarray(V), np.asarray(F)
    head = (f"ply\nformat binary_little_endian 1.0\nelement vertex {len(V)}\nproperty float x\nproperty float y\n"
            f"property float z\nelement face {len(F)}\nproperty list uchar int vertex_indices\nend_header\n")
    faces = np.zeros(len(F), dtype=[("n", "u1"), ("i", "<i4", (3,))])
    faces["n"], faces["i"] = 3, F
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(head.encode("ascii"))
        f.write(np.asarray(V, "<f4").tobytes())
        f.write(faces.tobytes())


def _bsdf(mid):
    kind, val, col = MATERIALS[mid]
    rgb = f'        <rgb name="color" value="{col[0]}, {col[1]}, {col[2]}"/>\n'
    if kind == "itu":
        return (f'    <bsdf type="itu-radio-material" id="{mid}">\n'
                f'        <string name="type" value="{val}"/>\n{rgb}    </bsdf>')
    return (f'    <bsdf type="radio-material" id="{mid}">\n'
            f'        <float name="relative_permittivity" value="{val[0]}"/>\n'
            f'        <float name="conductivity" value="{val[1]}"/>\n{rgb}    </bsdf>')


def write_xml(scene_dir, shapes, materials=None):
    """shapes: list of (shape id, material id[, flat]), the mesh of each is meshes/<shape id>.ply. flat adds
    face_normals (the flat normal of every triangle, for the simplified building meshes, whose long thin triangles
    would get normals bent around the corners otherwise). materials: the ones to declare, default all."""
    parts = ['<scene version="3.0.0">', '    <integrator type="path"/>'] + [_bsdf(m) for m in (materials or MATERIALS)]
    for sid, mid, *flat in shapes:
        fn = '        <boolean name="face_normals" value="true"/>\n' if flat and flat[0] else ''
        parts.append(f'    <shape type="ply" id="{sid}">\n        <string name="filename" value="meshes/{sid}.ply"/>\n'
                     f'{fn}        <ref id="{mid}"/>\n    </shape>')
    parts.append("</scene>")
    (Path(scene_dir) / "scene.xml").write_text("\n".join(parts))


def done(scene_dir, force=False):
    """True when the scene is already built (scene.xml and terrain grid there) and force is not set."""
    d = Path(scene_dir)
    if force or not ((d / "scene.xml").exists() and (d / "terrain_grid.npz").exists()):
        return False
    print(f"{d.name}: scene already built, loaded (--force to rebuild)")
    return True


def footprints(V, F):
    """One polygon per building, largest first."""
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    t = V[F][:, :, :2]
    a, b = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
    up = np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) > 1e-4
    g = unary_union([Polygon(x) for x in t[up]]).buffer(0.05, join_style=2).buffer(-0.05, join_style=2)
    return sorted((p for p in getattr(g, "geoms", [g]) if p.area > 5), key=lambda p: -p.area)


def sides(g):
    """Long and short side of the smallest rectangle around g [m]."""
    c = np.array(g.minimum_rotated_rectangle.exterior.coords)
    L = np.linalg.norm(np.diff(c[:3], axis=0), axis=1)
    return L.max(), L.min()


def sizes(M):
    """Rows of dict, one per building: position, sides, footprint, height above the ground, windows, glass area."""
    from scipy.interpolate import NearestNDInterpolator
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from shapely import contains_xy
    if "buildings_concrete" not in M:
        return []
    Vt = np.vstack([V for k, (V, F) in M.items() if k.startswith("terrain")])
    ground = NearestNDInterpolator(Vt[:, :2], Vt[:, 2])
    V, F = M["buildings_concrete"]
    c, A = np.zeros((0, 2)), np.zeros(0)
    if "windows_glass" in M:
        Vw, Fw = M["windows_glass"]
        a = np.linalg.norm(np.cross(Vw[Fw[:, 1]] - Vw[Fw[:, 0]], Vw[Fw[:, 2]] - Vw[Fw[:, 0]]), axis=1) / 2
        _, u = np.unique(Vw.round(3), axis=0, return_inverse=True)
        Fu = u.ravel()[Fw]
        G = coo_matrix((np.ones(2 * len(Fu)), (Fu[:, [0, 1]].ravel(), Fu[:, [1, 2]].ravel())), shape=(len(Vw),) * 2)
        lab = np.unique(connected_components(G, directed=False)[1][Fu[:, 0]], return_inverse=True)[1].ravel()
        A = np.bincount(lab, a)
        c = np.stack([np.bincount(lab, Vw[Fw][:, :, i].mean(1) * a) / A for i in (0, 1)], 1)
    rows = []
    for i, p in enumerate(footprints(V, F)):
        q = p.buffer(0.2)
        k = contains_xy(q, V[:, 0], V[:, 1])
        w = contains_xy(q, c[:, 0], c[:, 1]) if len(c) else np.zeros(0, bool)
        L, B = sides(p)
        x, y = p.representative_point().coords[0]
        rows.append({"building": i + 1, "x [m]": x, "y [m]": y, "long side [m]": L, "short side [m]": B,
                     "footprint [m2]": p.area, "height [m]": V[k, 2].max() - float(ground(p.centroid.x, p.centroid.y)),
                     "windows": int(w.sum()), "glass [m2]": float(A[w].sum())})
    return rows
