"""Scenes, sources and trajectories: the layouts of the circle datasets (built with the first version of the code,
tests/reference/) are rebuilt exactly. plain and rural need their raw data and scene (skipped otherwise)."""
from pathlib import Path

import numpy as np
import pytest

from src.scene import trajectory as T
from src.scene.layout import ROOT, make, split

REF = {"plain_circle": "scenario1_circle", "rural_circle": "scenario2_circle", "urbansynth_circle": "urbancircle_d1"}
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
    assert len(w) == 231 and np.array_equal(select(w, "lawn10x5"), np.arange(231))
    from src.scene.layout import on_route
    k = on_route(w, [[0, 30], [100, 30], [100, 60], [0, 60]])               # street: lawn waypoints along a route
    assert len(k) == 21 + 2 + 21 and np.linalg.norm(np.diff(w[k, :2], axis=0), axis=1).max() <= 10 + 1e-9
    for s, n, step in (("lawn20x10", 66, 20), ("lawn20x20", 36, 20)):
        k = select(w, s)
        d = np.linalg.norm(np.diff(w[k, :2], axis=0), axis=1)
        assert len(k) == n and d.max() <= step + 1e-9                  # continuous: no jump at the line change
    with pytest.raises(ValueError):
        select(w, "lawn7")


@pytest.mark.parametrize("name", list(REF))
def test_layout_as_reference(name):
    if name in NEEDS and not NEEDS[name].exists():
        pytest.skip(f"{NEEDS[name]} missing")
    a = np.load(make(name))
    b = np.load(Path(__file__).parent / "reference" / f"layout_{REF[name]}.npz", allow_pickle=True)
    for k in ("sources", "heights", "waypoints"):
        assert a[k].shape == b[k].shape and np.allclose(a[k], b[k], atol=1e-9, rtol=0), k


def test_names():
    assert split("rural_lawn") == ("rural", "lawn") and split("plain_circle100") == ("plain", "circle100")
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
