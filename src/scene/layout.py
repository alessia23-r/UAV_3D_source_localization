"""
Layout of a scenario (scene + trajectory, configs/scenarios.json): the sources of the scene (drawn once, shared by
all its trajectories) and the waypoints of the trajectory, in the frame of the scene, z above the ground.

    scenes/<scene>/sources.npz            xy (n, 2), heights (n,), density
    scenes/<scene>/layouts/<traj>.npz     sources (n, 3: x, y, height above ground), heights, waypoints (W, 3: x, y,
                                          height above the ground under the first waypoint), the format read by
                                          src/dataset/generate.py; one key per named subset of the trajectory (street,
                                          ...): indices of its waypoints, in flight order
A trajectory may override its parameters for one scene (per_scene); a route trajectory takes the vertices of the scene
(routes) and exists only for the scenes listed there. A named subset (subsets) is given per scene as
route vertices on the grid of the serpentine (its waypoints on the route, in route order) or as {"around": k} (the
ring of lines just outside the buildings grown by margin, builder.footprint(), moved k lines outwards; with
"sides": "NE" only those sides of the ring, contiguous, e.g. an L); a subset waypoint closer than margin to a
building stops the build. In a scene with an irregular outline and tall buildings (builder.free_flight(), urbandlr) the
drone flies only over the delivered terrain and around the buildings that reach its height (trajectory.go_around).
Every file is written once and loaded afterwards (--force to rebuild). The scene itself is built first if missing.

    python -m src.scene.layout plain_circle [--force]
"""
import argparse
import importlib
import json
from pathlib import Path

import numpy as np

from src.scene.trajectory import waypoints, go_around

ROOT = Path(__file__).resolve().parents[2]
CONFIG = json.loads((ROOT / "configs" / "scenarios.json").read_text())


def split(name):
    """'plain_circle' -> ('plain', 'circle')."""
    scene, _, traj = name.partition("_")
    if scene not in CONFIG["scenes"] or traj not in CONFIG["trajectories"]:
        raise ValueError(f"{name}: unknown scene or trajectory (configs/scenarios.json)")
    return scene, traj


def builder(scene):
    return importlib.import_module(f"src.scene.{CONFIG['scenes'][scene]['builder']}")


def params(scene, traj):
    """Parameters of the trajectory for this scene (per_scene overrides), without the named subsets."""
    p = dict(CONFIG["trajectories"][traj])
    p.update(p.pop("per_scene", {}).get(scene, {}))
    p.pop("subsets", None)
    if "routes" in p:
        routes = p.pop("routes")
        if scene not in routes:
            raise ValueError(f"{scene}_{traj}: no route for {scene} (configs/scenarios.json)")
        p["route"] = routes[scene]
    return p


def on_route(W, route, tol=0.5):
    """Indices of the waypoints lying on the polyline route, in route order (a closed route is not repeated)."""
    R, P, out = np.asarray(route, float), W[:, :2], []
    for a, b in zip(R[:-1], R[1:]):
        ab = b - a
        t = (P - a) @ ab / (ab @ ab)
        d = np.linalg.norm(P - (a + np.clip(t, 0, 1)[:, None] * ab), axis=1)
        e = tol / np.sqrt(ab @ ab)
        i = np.flatnonzero((d < tol) & (t > -e) & (t < 1 + e))
        for k in i[np.argsort(t[i])]:
            if not out or out[-1] != k:
                out.append(int(k))
    if len(out) > 1 and out[-1] == out[0]:
        out.pop()
    return np.array(out, int)


def around(W, fp, margin, k=0, sides="SENW"):
    """Route on the lawn grid: the lawn lines and columns outside the footprint grown by margin, k lines further out;
    only the given sides of the ring (S, E, N, W, contiguous along the ring), all four: the closed ring."""
    x0, y0, x1, y1 = fp.buffer(margin).bounds
    xs, ys = np.unique(W[:, 0].round(3)), np.unique(W[:, 1].round(3))
    lo = lambda v, t: v[v < t][::-1][k]
    hi = lambda v, t: v[v > t][k]
    try:
        a, b, c, d = lo(xs, x0), hi(xs, x1), lo(ys, y0), hi(ys, y1)
    except IndexError:
        raise ValueError(f"around {k}: not enough lawn lines outside the buildings on every side")
    ring = "SENW"                                             # S: (a,c) -> (b,c), E: -> (b,d), N: -> (a,d), W: -> (a,c)
    corner = [[a, c], [b, c], [b, d], [a, d]]
    if sorted(sides) == sorted(ring):
        return corner + [corner[0]]
    for r in range(4):                                        # the rotation where the sides come first, contiguous
        if set((ring[r:] + ring[:r])[:len(sides)]) == set(sides):
            return [corner[(r + i) % 4] for i in range(len(sides) + 1)]
    raise ValueError(f"around sides {sides!r}: not contiguous along the ring S, E, N, W")


def subsets(W, B, scene, traj):
    """{name: indices} of the named subsets of the trajectory for this scene."""
    return {k: route_subset(W, B, scene, traj, k, st)
            for k, st in CONFIG["trajectories"][traj].get("subsets", {}).items() if scene in st}


def route_subset(W, B, scene, traj, name, st):
    """Indices of the waypoints on the route of the subset (checked against the buildings)."""
    fp = B.footprint()
    r = st[scene]
    route = around(W, fp, st["margin"], r["around"], r.get("sides", "SENW")) if isinstance(r, dict) else r
    idx = on_route(W, route)
    from shapely.geometry import Point
    d = np.array([fp.distance(Point(x, y)) for x, y in W[idx, :2]])
    if len(idx) < 2 or d.min() < st["margin"]:
        raise ValueError(f"{scene}_{traj}: {name} with {len(idx)} waypoints, {d.min():.1f} m from a building "
                         f"(margin {st['margin']:g} m)")
    print(f"{scene}_{traj}: subset {name} {len(idx)} of {len(W)} waypoints, at least {d.min():.1f} m from the buildings")
    return idx


def fly_free(W, B, scene, wp, closed, line=None):
    """The flight inside builder.free_flight at its own height, which is set by the ground under the first waypoint. line:
    label of the line of every waypoint of a serpentine, the lines less than half as long as the longest are left out."""
    from src.dataset.terrain import Terrain
    ground = Terrain(ROOT / "scenes" / scene / "terrain_grid.npz").ground_z
    z = None
    for _ in range(5):                                        # the first waypoint can move, and the height with it
        z0 = z if z is not None else ground(*W[0, :2]) + W[0, 2]
        free = B.free_flight(z0)
        if line is not None:
            from shapely import contains_xy
            n = np.bincount(line, contains_xy(free, W[:, 0], W[:, 1]))
            W, line = W[(n >= n.max() / 2)[line]], None
        Q = go_around(W, free, wp, closed)
        z = ground(*Q[0, :2]) + Q[0, 2]
        if abs(z - z0) < 0.05:
            return Q
    raise ValueError(f"{scene}: the flight height does not settle")


def scene_sources(scene, force=False):
    f = ROOT / "scenes" / scene / "sources.npz"
    dens = CONFIG["scenes"][scene]["density"]
    if f.exists() and not force:
        z = np.load(f)
        if float(z["density"]) == dens:
            return z["xy"], z["heights"]
    xy, h = builder(scene).sources(dens)
    np.savez(f, xy=xy, heights=h, density=dens)
    print(f"{scene}: {len(xy)} sources ({dens:g} per m2) -> {f}")
    return xy, h


def make(name, force=False):
    scene, traj = split(name)
    f = ROOT / "scenes" / scene / "layouts" / f"{traj}.npz"
    if f.exists() and not force:
        return f
    B = builder(scene)
    B.build()
    xy, h = scene_sources(scene, force)
    p = params(scene, traj)
    W = waypoints(B.area(), p.pop("kind"), **p)
    if hasattr(B, "free_flight"):                             # irregular terrain, tall buildings
        n = len(W)
        if traj == "lawn":                                    # first line forwards or backwards: the shorter flight
            k = 0 if p.get("along") == "v" else 1
            Q = [fly_free(w, B, scene, p["wp"], False, np.unique(w[:, k].round(2), return_inverse=True)[1])
                 for w in (W, waypoints(B.area(), "lawn", **p, flip=True))]
            W = min(Q, key=lambda w: np.linalg.norm(np.diff(w[:, :2], axis=0), axis=1).sum())
        else:
            W = fly_free(W, B, scene, p["wp"], closed=traj.startswith("circle"))
        print(f"{name}: {n} waypoints -> {len(W)}, over the ground and around the tall buildings")
    extra = subsets(W, B, scene, traj)
    f.parent.mkdir(parents=True, exist_ok=True)
    np.savez(f, sources=np.c_[xy, h], heights=h, waypoints=W, **extra)
    print(f"{name}: {len(xy)} sources, {len(W)} waypoints at {W[0, 2]:g} m -> {f}")
    return f


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("scenario")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    make(a.scenario, a.force)
