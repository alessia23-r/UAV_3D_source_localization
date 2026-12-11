"""Scenes, sources and trajectories: the layouts of the circle datasets (built with the first version of the code,
tests/reference/) are rebuilt exactly. plain and rural need their raw data and scene (skipped otherwise)."""
from pathlib import Path

import numpy as np
import pytest

from src.scene import trajectory as T
from src.scene.layout import ROOT, make, split

REF = {"plain_circle": "scenario1_circle", "rural_circle": "scenario2_circle"}
NEEDS = {"plain_circle": ROOT / "data" / "raw" / "dgm1_669_5328.tif",
         "rural_circle": ROOT / "scenes" / "rural" / "meshes" / "terrain_ground.ply"}


def square(L=100.0):
    return dict(o=np.zeros(2), u=np.array([1.0, 0.0]), v=np.array([0.0, 1.0]), Lu=L, Lv=L)


def test_lawn_and_circle():
    w = T.lawn(square(), alt=20.0)
    assert w.shape == (66, 3) and np.allclose(w[0], [0, 0, 20]) and np.allclose(w[10], [100, 0, 20])
    assert np.allclose(w[11], [100, 20, 20])                           # serpentine: the second line comes back
    assert len(T.lawn(square(), part=0.5)) == 36 and T.lawn(square(), alt=100.0)[0, 2] == 100
    c = T.circle(square())
    assert len(c) == 21 and np.allclose(np.linalg.norm(c[:, :2] - 50, axis=1), 100 / 3)


def test_lawn_subsets():
    from src.common.waypoints import select
    w = T.lawn(square(), alt=20.0, line=10.0, wp=5.0)
    v = T.lawn(square(), alt=20.0, line=10.0, wp=5.0, along="v")
    assert len(w) == 231 and np.array_equal(select(v, "lawn10x5"), np.arange(231))     # always flown with lines along y
    from src.scene.layout import on_route
    k = on_route(w, [[0, 30], [100, 30], [100, 60], [0, 60]])               # street: lawn waypoints along a route
    assert len(k) == 21 + 2 + 21 and np.linalg.norm(np.diff(w[k, :2], axis=0), axis=1).max() <= 10 + 1e-9
    for s, n, step in (("lawn20x10", 66, 20), ("lawn20x20", 36, 20)):
        k = select(v, s)
        d = np.linalg.norm(np.diff(v[k, :2], axis=0), axis=1)
        assert len(k) == n and d.max() <= step + 1e-9                  # continuous: no jump at the line change
    with pytest.raises(ValueError):
        select(w, "lawn7")


def test_grid_nodes():
    """grid_nodes: the nodes of a lawn subset of the serpentine at 20 m, in the same order, without detours (lawn100 uses lawn20x20)."""
    from shapely.geometry import box
    from src.scene.layout import grid_nodes
    from src.common.waypoints import select
    w = T.lawn(square(130.0), alt=20.0, line=20.0, wp=20.0, along="v", shift=5.0)
    g = T.go_around(w, box(-1, -1, 131, 131).difference(box(40, 35, 55, 65)), 20.0)      # a detour on one line
    n = grid_nodes(g, "lawn40x40")
    want = [p for p in w[select(w, "lawn40x40"), :2] if not (40 < p[0] < 55 and 35 < p[1] < 65)]
    assert np.allclose(n[:, :2], want)
    assert np.array_equal(select(n, "lawn40x40"), np.arange(len(n)))


@pytest.mark.parametrize("scene,n,n40,subsets", [("plain", 36, 9, dict(half=18, corners=4, square=4)),
                                                 ("rural", 60, 15, dict(street=22, lshape=12, half=30, corners=4, square=4)),
                                                 ("urbandlr", 185, 48, dict(street=13, cross=12, around6=12, half=102, perimeter=49, corners=4, square=4))])
def test_lawn100(scene, n, n40, subsets):
    """lawn100: the nodes of lawn20x20 of lawn at 100 m, in the same order, without the detours; the named subsets of lawn
    on the same points; its lawn40x40 is the lawn100 of the first version (the nodes of lawn40x40 of lawn)."""
    from src.common.waypoints import select
    from src.scene.layout import grid_nodes
    a, b = np.load(make(f"{scene}_lawn")), np.load(make(f"{scene}_lawn100"))
    W, V = a["waypoints"], b["waypoints"]
    assert len(V) == n and np.allclose(V[:, 2], 100.0) and np.allclose(V[:, :2], grid_nodes(W, "lawn20x20", f"{scene}_lawn")[:, :2])
    assert np.array_equal(select(V, "lawn20x20"), np.arange(n))
    assert np.allclose(V[select(V, "lawn40x40"), :2], grid_nodes(W, "lawn40x40", f"{scene}_lawn")[:, :2]) and len(select(V, "lawn40x40")) == n40
    assert np.array_equal(a["sources"], b["sources"])
    got = {k: len(b[k]) for k in b.files if k not in ("sources", "heights", "waypoints")}
    assert got == subsets
    for k in got:                                                      # the same points, in the same order
        P = W[a[k], :2]
        P = P[np.linalg.norm(P[:, None] - V[None, :, :2], axis=2).min(1) < 0.05]
        assert np.allclose(V[select(V, k, f"{scene}_lawn100"), :2], P)


@pytest.mark.parametrize("name", list(REF))
def test_layout_as_reference(name):
    if name in NEEDS and not NEEDS[name].exists():
        pytest.skip(f"{NEEDS[name]} missing")
    a = np.load(make(name))
    b = np.load(Path(__file__).parent / "reference" / f"layout_{REF[name]}.npz", allow_pickle=True)
    for k in ("sources", "heights", "waypoints"):
        assert a[k].shape == b[k].shape and np.allclose(a[k], b[k], atol=1e-9, rtol=0), k


def test_names():
    assert split("rural_lawn") == ("rural", "lawn") and split("plain_lawn100") == ("plain", "lawn100")
    with pytest.raises(ValueError):
        split("rural_nothing")


def test_urbandlr_scene():
    """Scene 3 from the STL: one ground surface without holes outside the buildings, no downward copy of the floors."""
    from src.scene import build_urbandlr as U
    from src.scene.meshio import read_ply
    if not U.RAW.exists():
        pytest.skip(f"{U.RAW} missing")
    U.build()
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    Vt, Ft = read_ply(U.OUT / "meshes" / "terrain_ground.ply")
    g = unary_union([Polygon(t) for t in Vt[Ft][:, :, :2] if Polygon(t).area > 1e-9])
    holes = unary_union([Polygon(r) for p in getattr(g, "geoms", [g]) for r in p.interiors])
    assert len(getattr(g, "geoms", [g])) == 1 and holes.difference(U.footprint().buffer(0.1)).area < 1.0
    Vb, Fb = read_ply(U.OUT / "meshes" / "buildings_concrete.ply")
    n = np.cross(Vb[Fb[:, 1]] - Vb[Fb[:, 0]], Vb[Fb[:, 2]] - Vb[Fb[:, 0]])
    a = np.linalg.norm(n, axis=1)
    assert ((n[:, 2] / np.maximum(a, 1e-12) < -0.9) * a / 2).sum() < 0.02 * (a / 2).sum()   # undersides only (overhangs)


def test_urbandlr_windows():
    """110 panes on 4 buildings, 2 triangles each."""
    from src.scene import build_urbandlr as U
    from src.scene.meshio import read_ply, sizes
    if not U.RAW.exists():
        pytest.skip(f"{U.RAW} missing")
    M = {f.stem: read_ply(f) for f in (U.OUT / "meshes").glob("*.ply")}
    n = [r["windows"] for r in sizes(M)]
    assert len(M["windows_glass"][1]) == 220 and len(n) == 13 and sorted(x for x in n if x) == [14, 28, 32, 36]


@pytest.mark.parametrize("traj", ["circle", "lawn", "lawn100"])
def test_urbandlr_flight(traj):
    """The whole path, not only the waypoints, stays over the ground and away from what reaches the flight height."""
    from shapely.geometry import LineString, Polygon
    from src.dataset.terrain import Terrain
    from src.scene import build_urbandlr as U
    W = np.load(make(f"urbandlr_{traj}"))["waypoints"]
    P = np.r_[W[:, :2], W[:1, :2]] if traj == "circle" else W[:, :2]
    z = Terrain(U.OUT / "terrain_grid.npz").ground_z(*W[0, :2]) + W[0, 2]
    path, tall = LineString(P), U.tall(z - U.CLEARANCE)
    assert Polygon(U.outline().exterior).contains(path)
    assert traj == "lawn100" or np.linalg.norm(np.diff(P, axis=0), axis=1).max() < 36   # lawn100: no node where lawn has none
    assert tall.is_empty or path.distance(tall) > U.FLIGHT_MARGIN - 0.1
    assert path.distance(U.tall(30.0)) > U.FLIGHT_MARGIN - 0.1             # the tower, at every height


def test_go_around_keeps_a_free_flight():
    from shapely.geometry import box
    w = T.lawn(square(), alt=20.0)
    assert T.go_around(w, box(-1, -1, 101, 101), 10.0) is w
    g = T.go_around(w, box(-1, -1, 101, 101).difference(box(45, 35, 55, 65)), 10.0)
    assert len(g) >= len(w) - 2 and not any(45 < x < 55 and 35 < y < 65 for x, y, _ in g)


def test_lawn_subsets_urbandlr():
    """Lines along y with a detour: 20 x 20 is the whole flight, a coarser one keeps whole lines, detour included."""
    from src.common.waypoints import select
    q = np.load(make("urbandlr_lawn"))["waypoints"]
    assert np.array_equal(select(q, "lawn20x20"), np.arange(len(q)))
    k = select(q, "lawn40x20")
    assert len(np.unique(k)) == len(k) and 0.4 * len(q) < len(k) < 0.6 * len(q)
    assert len(select(np.load(make("plain_lawn"))["waypoints"], "lawn20x20")) == 36


@pytest.mark.parametrize("scene,n,subsets", [("plain", 36, dict(half=18, corners=4, square=4)),
                                             ("rural", 60, dict(street=22, lshape=12, half=30, corners=4, square=4)),
                                             ("urbandlr", 190, dict(street=13, cross=12, around6=13, half=102, perimeter=49, corners=4, square=4))])
def test_grid_20(scene, n, subsets):
    """The serpentine is on the 20 x 20 m grid in every scene, flown in the order of lawn20x20."""
    from src.common.waypoints import select
    z = np.load(make(f"{scene}_lawn"))
    q = z["waypoints"]
    assert len(q) == n and np.array_equal(select(q, "lawn20x20"), np.arange(n))
    assert {k: len(z[k]) for k in z.files if k not in ("sources", "heights", "waypoints")} == subsets
