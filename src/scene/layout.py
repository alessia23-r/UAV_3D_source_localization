"""
Layout of a scenario (scene + trajectory, configs/scenarios.json): the sources of the scene (drawn once, shared by
all its trajectories) and the waypoints of the trajectory, in the frame of the scene, z above the ground.

    scenes/<scene>/sources.npz            xy (n, 2), heights (n,), density
    scenes/<scene>/layouts/<traj>.npz     sources (n, 3: x, y, height above ground), heights, waypoints (W, 3: x, y,
                                          height above the ground under the first waypoint), the format read by
                                          src/dataset/generate.py; one key per named subset of the trajectory (street,
                                          ...): indices of its waypoints, in flight order
A trajectory may override its parameters for one scene (per_scene); a nodes trajectory flies over the grid nodes of a
subset of another serpentine (lawn100: the nodes of lawn20x20 of lawn, at 100 m), so the two flights differ only
in height, and it takes the named subsets of that serpentine on the same nodes (node_subsets); a route trajectory takes the vertices of the scene
(routes) and exists only for the scenes listed there. A named subset (subsets) is given per scene as
route vertices on the grid of the serpentine (its waypoints on the route, in route order) or as {"around": k} (the
ring of lines just outside the buildings grown by margin, builder.footprint(), moved k lines outwards; with
"sides": "NE" only those sides of the ring, contiguous, e.g. an L; with "near": [x, y] only the building nearest to
that point, and only that one is kept at margin: the others may be flown over) or as {"corner": "NW", "frac": 0.5} (the waypoints of lawn20x20 in that corner of the flight), {"half": "W"} (the
west half of lawn20x20), {"perimeter": true} (the border of lawn20x20), {"corners": true} (its 4 corners),
{"square": 20} (a square of that side on the traced grid, the nearest to the centre of the area), {"free": true} (the waypoints of
lawn20x20 at least margin from every building) or {"streets": "NW-SE"} (one pass between two sides or corners
along the streets, never over a building); {"rect": [x0, x1, y0, y1]} (the closed
rectangle through those grid lines, from its north west corner, not checked against the buildings); "drop_first" and
"drop_last": k leave out the first or last k waypoints of such a subset; a subset waypoint closer than margin to a
building stops the build. In a scene with an irregular outline and tall buildings (builder.free_flight(), urbandlr) the
drone flies only over the delivered terrain and around the buildings that reach its height (trajectory.go_around).
Every file is written once and loaded afterwards (--force to rebuild). The scene itself is built first if missing.

    python -m src.scene.layout plain_lawn [--force] [--subsets]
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
    """'plain_lawn100' -> ('plain', 'lawn100')."""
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


def grid_values(v, tol=0.5):
    """The coordinates of the grid lines along one axis: values shared by more than two waypoints (not the detours)."""
    u, n = np.unique(v.round(1), return_counts=True)
    return u[n > 2]


def grid_nodes(W, which, scenario=None):
    """The waypoints of the serpentine subset which (lawn<L>x<S>) that lie on its grid, in its flight order, without the
    detours around the buildings."""
    from src.common.waypoints import select
    k = select(W, which, scenario)
    xs, ys = grid_values(W[:, 0]), grid_values(W[:, 1])
    on = lambda v, g: np.abs(v[:, None] - g[None]).min(1) < 0.05
    return W[k[on(W[k, 0], xs) & on(W[k, 1], ys)]].copy()


def around(W, fp, margin, k=0, sides="SENW", near=None):
    """Route on the lawn grid: the lawn lines and columns outside the footprint grown by margin, k lines further out;
    only the given sides of the ring (S, E, N, W, contiguous along the ring), all four: the closed ring. near (x, y):
    only the building of the footprint nearest to that point."""
    if near is not None:
        from shapely.geometry import Point
        fp = min(getattr(fp, "geoms", [fp]), key=lambda g: g.distance(Point(near)))
    x0, y0, x1, y1 = fp.buffer(margin).bounds
    xs, ys = grid_values(W[:, 0]), grid_values(W[:, 1])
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
    """{name: indices} of the named subsets of the trajectory for this scene (a nodes trajectory: those of the serpentine
    it flies over)."""
    p = CONFIG["trajectories"][traj]
    if p["kind"] == "nodes":
        return node_subsets(W, scene, p["of"])
    return {k: route_subset(W, B, scene, traj, k, st)
            for k, st in CONFIG["trajectories"][traj].get("subsets", {}).items() if scene in st}


def node_subsets(W, scene, of):
    """The named subsets of the serpentine `of` of the scene on the waypoints W of a nodes trajectory over it: the same
    points in the same order, the detours of `of` (not nodes of W) left out."""
    z = np.load(make(f"{scene}_{of}"))
    V, out = z["waypoints"], {}
    for k in z.files:
        if k in ("sources", "heights", "waypoints"):
            continue
        d = np.linalg.norm(V[z[k], None, :2] - W[None, :, :2], axis=2)
        ok = d.min(1) < 0.05
        out[k] = d.argmin(1)[ok]
        print(f"{scene}: subset {k} of {of} {len(ok)} wp -> {ok.sum()} nodes")
    return out


def corner(W, which="NW", frac=0.5):
    """The waypoints of lawn20x20 in one corner of the flight (frac of each side), in the order of lawn20x20."""
    from src.common.waypoints import lawn_subset
    base = lawn_subset(W, 20.0, 20.0)
    lo, hi = W[:, :2].min(0), W[:, :2].max(0)
    x, y = W[base, 0], W[base, 1]
    ix = (x <= lo[0] + frac * (hi[0] - lo[0]) + 0.5 if "W" in which else
          x >= hi[0] - frac * (hi[0] - lo[0]) - 0.5 if "E" in which else np.ones(len(x), bool))
    iy = (y >= hi[1] - frac * (hi[1] - lo[1]) - 0.5 if "N" in which else
          y <= lo[1] + frac * (hi[1] - lo[1]) + 0.5 if "S" in which else np.ones(len(y), bool))
    return base[ix & iy]


def corners(W):
    """The 4 waypoints of lawn20x20 nearest to the corners of the flown area: NW, NE, SE, SW."""
    from src.common.waypoints import lawn_subset
    base = lawn_subset(W, 20.0, 20.0)
    lo, hi = W[base, :2].min(0), W[base, :2].max(0)
    return np.array([base[np.argmin(np.linalg.norm(W[base, :2] - c, axis=1))]
                     for c in ([lo[0], hi[1]], hi, [hi[0], lo[1]], lo)])


def square(W, side):
    """Closed square of the given side on the traced grid, the one whose centre is nearest to the centre of the flown
    area (on a tie the west and south one)."""
    lo, hi = W[:, :2].min(0), W[:, :2].max(0)
    c = (lo + hi) / 2

    def first(g, ci):                                         # lower side of the square along one axis
        ok = [v for v in g if np.abs(g - (v + side)).min() < 0.05]
        return min(ok, key=lambda v: (round(abs(v + side / 2 - ci), 1), v))
    x0, y0 = first(grid_values(W[:, 0]), c[0]), first(grid_values(W[:, 1]), c[1])
    x1, y1 = x0 + side, y0 + side
    return on_route(W, [[x0, y1], [x1, y1], [x1, y0], [x0, y0], [x0, y1]])


def streets(W, fp, margin, ends="NW-SE"):
    """One pass across the area along the streets: the shortest flight between the waypoints of lawn20x20 nearest to
    two sides or corners of the area (ends, e.g. "NW-SE", "W-E"), over the waypoints at least margin from every
    building, from one to a neighbour (at most 30 m) only where the straight step keeps margin from the buildings."""
    from scipy.sparse.csgraph import dijkstra
    from shapely.geometry import LineString, Point
    from shapely.prepared import prep
    from src.common.waypoints import lawn_subset
    base = lawn_subset(W, 20.0, 20.0)
    P = W[base, :2]
    ok = np.array([fp.distance(Point(p)) >= margin for p in P])
    base, P = base[ok], P[ok]
    grown, n = prep(fp.buffer(margin - 0.5)), len(P)
    D = np.zeros((n, n))
    for i in range(n):
        for j in range(i):
            d = np.linalg.norm(P[i] - P[j])
            if d <= 30.0 and not grown.intersects(LineString([P[i], P[j]])):
                D[i, j] = D[j, i] = d
    lo, hi, mid = P.min(0), P.max(0), (P.min(0) + P.max(0)) / 2
    where = dict(NW=[lo[0], hi[1]], NE=hi, SE=[hi[0], lo[1]], SW=lo, N=[mid[0], hi[1]], S=[mid[0], lo[1]],
                 W=[lo[0], mid[1]], E=[hi[0], mid[1]])
    a, b = (int(np.argmin(np.linalg.norm(P - np.asarray(where[e]), axis=1))) for e in ends.split("-"))
    d, prev = dijkstra(D, indices=a, return_predecessors=True)
    if not np.isfinite(d[b]):
        raise ValueError(f"streets {ends}: no way along the streets")
    path = [b]
    while path[-1] != a:
        path.append(prev[path[-1]])
    return base[np.array(path[::-1])]


def perimeter(W):
    """The waypoints of lawn20x20 on the outer border of the flown area (union of 20 m squares around them, holes left
    out), in order along that border, from the one nearest to the north west corner."""
    from shapely.geometry import Point, box
    from shapely.ops import unary_union
    from src.common.waypoints import lawn_subset
    base = lawn_subset(W, 20.0, 20.0)
    P = W[base, :2]
    area = unary_union([box(x - 10.5, y - 10.5, x + 10.5, y + 10.5) for x, y in P])
    ring = max(getattr(area, "geoms", [area]), key=lambda g: g.area).exterior
    edge = np.array([ring.distance(Point(p)) <= 11.0 for p in P])
    idx = base[edge][np.argsort([ring.project(Point(p)) for p in P[edge]])]
    nw = np.argmin(W[idx, 0] - W[idx, 1])
    return np.r_[idx[nw:], idx[:nw]]


def free(W, fp, margin):
    """The waypoints of lawn20x20 at least margin from every building, in the order of lawn20x20 (the drone may pass
    over a low building between two of them)."""
    from shapely.geometry import Point
    from src.common.waypoints import lawn_subset
    base = lawn_subset(W, 20.0, 20.0)
    return base[np.array([fp.distance(Point(x, y)) >= margin for x, y in W[base, :2]])]


def route_subset(W, B, scene, traj, name, st):
    """Indices of the waypoints of the subset: on a route (vertices, or around the buildings, checked against them) or
    in a corner of the flight (corner, not checked: the serpentine may fly over the low buildings)."""
    r = st[scene]
    if isinstance(r, dict) and set(r) & {"corner", "half", "perimeter", "free", "corners", "square", "streets", "rect"}:
        x0, x1, y0, y1 = r.get("rect", (0, 0, 0, 0))
        idx = (on_route(W, [[x0, y1], [x1, y1], [x1, y0], [x0, y0], [x0, y1]]) if "rect" in r else
               corner(W, r["corner"], r.get("frac", 0.5)) if "corner" in r else
               corner(W, r["half"], 0.5) if "half" in r else
               perimeter(W) if "perimeter" in r else
               corners(W) if "corners" in r else
               square(W, r["square"]) if "square" in r else
               streets(W, B.footprint(), st.get("margin", 3.0), r["streets"]) if "streets" in r else
               free(W, B.footprint(), st.get("margin", 3.0)))
        idx = idx[int(r.get("drop_first", 0)):len(idx) - int(r.get("drop_last", 0))]   # first / last waypoints left out
        step = np.linalg.norm(np.diff(W[idx, :2], axis=0), axis=1).max()
        print(f"{scene}_{traj}: subset {name} {len(idx)} of {len(W)} waypoints, longest step {step:.0f} m")
        return idx
    fp = B.footprint()
    route = (around(W, fp, st["margin"], r["around"], r.get("sides", "SENW"), r.get("near"))
             if isinstance(r, dict) else r)
    idx = on_route(W, route)
    from shapely.geometry import Point
    if isinstance(r, dict) and r.get("near") is not None:     # around one building: the others may be flown over
        fp = min(getattr(fp, "geoms", [fp]), key=lambda g: g.distance(Point(r["near"])))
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


def make(name, force=False, only_subsets=False):
    scene, traj = split(name)
    f = ROOT / "scenes" / scene / "layouts" / f"{traj}.npz"
    if f.exists() and only_subsets:                           # new named subsets, the waypoints and sources unchanged
        z = dict(np.load(f))
        z = {k: v for k, v in z.items() if k in ("sources", "heights", "waypoints")}
        extra = subsets(z["waypoints"], builder(scene), scene, traj)
        np.savez(f, **z, **extra)
        print(f"{name}: subsets {', '.join(f'{k} ({len(v)} wp)' for k, v in extra.items())} -> {f}")
        return f
    if f.exists() and not force:
        return f
    B = builder(scene)
    B.build()
    xy, h = scene_sources(scene, force)
    p = params(scene, traj)
    kind = p.pop("kind")
    if kind == "nodes":                                       # the nodes of a coarser grid of another serpentine
        base = f"{scene}_{p['of']}"
        W = grid_nodes(np.load(make(base))["waypoints"], p["grid"], base)
        W[:, 2] = p["alt"]
    else:
        W = waypoints(B.area(), kind, **p)
    if hasattr(B, "free_flight"):                             # irregular terrain, tall buildings
        n, step = len(W), p.get("wp", 40.0)
        if kind == "lawn":                                    # first line forwards or backwards: the shorter flight
            k = 0 if p.get("along") == "v" else 1
            Q = [fly_free(w, B, scene, step, False, np.unique(w[:, k].round(2), return_inverse=True)[1])
                 for w in (W, waypoints(B.area(), "lawn", **p, flip=True))]
            W = min(Q, key=lambda w: np.linalg.norm(np.diff(w[:, :2], axis=0), axis=1).sum())
        else:
            W = fly_free(W, B, scene, step, closed=kind == "circle")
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
    ap.add_argument("--subsets", action="store_true", help="only the named subsets again, waypoints and sources unchanged")
    a = ap.parse_args()
    make(a.scenario, a.force, a.subsets)
