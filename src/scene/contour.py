"""
Contours of a scene for the figures (top view, scene frame, metres): the outline of the terrain, the footprints
of the buildings (union of the roof triangles of buildings_*.ply projected on the ground) and the paved areas
(terrain_paved.ply). Every item is a shapely geometry, None if the scene has none.
"""
from functools import lru_cache
from pathlib import Path

import numpy as np
import trimesh
from shapely.geometry import Polygon
from shapely.ops import unary_union

ROOT = Path(__file__).resolve().parents[2]


def _flat_union(mesh):
    """Union of the triangles of a mesh projected on the ground plane."""
    tri = mesh.vertices[mesh.faces][:, :, :2]
    a, b = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    area = 0.5 * np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])
    return unary_union([Polygon(t) for t in tri[area > 1e-6]]).buffer(0.05).buffer(-0.05)


@lru_cache(maxsize=None)
def contour(scene):
    d = ROOT / "scenes" / scene / "meshes"
    out = dict(terrain=None, buildings=None, paved=None)
    ground = trimesh.load(d / "terrain_ground.ply", process=False)
    out["terrain"] = _flat_union(ground)
    if (d / "terrain_paved.ply").exists():
        out["paved"] = _flat_union(trimesh.load(d / "terrain_paved.ply", process=False))
    b = sorted(d.glob("buildings_*.ply"))
    if b:
        m = trimesh.util.concatenate([trimesh.load(f, process=False) for f in b])
        up = m.face_normals[:, 2] > 0.3                        # roofs and the upper side of the parts, not the walls
        out["buildings"] = _flat_union(trimesh.Trimesh(m.vertices, m.faces[up], process=False))
    return out


def draw(ax, scene, terrain=True, buildings=True, paved=True):
    """Draw the contours of a scene on a matplotlib axis: buildings filled light grey on top of the data (zorder 3.5),
    so that a heatmap cell that crosses a building is coloured only outside it, and their outlines on top (zorder 4);
    terrain outline and paved areas (hatched) as thin lines."""
    c = contour(scene)

    def parts(g):
        return [] if g is None else (list(g.geoms) if hasattr(g, "geoms") else [g])

    if terrain:
        for p in parts(c["terrain"]):
            ax.plot(*p.exterior.xy, color="0.35", lw=0.8, zorder=4)
    if paved:
        for p in parts(c["paved"]):
            ax.fill(*p.exterior.xy, facecolor="none", edgecolor="0.55", hatch="///", lw=0.5, zorder=0.6)
    if buildings:
        for p in parts(c["buildings"]):
            ax.fill(*p.exterior.xy, facecolor="0.85", edgecolor="none", zorder=3.5)
            ax.plot(*p.exterior.xy, color="k", lw=1.2, zorder=4)
