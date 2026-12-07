"""
Drone trajectories over the flight area of a scene (a rectangle: corner o, long axis u, short axis v, sides Lu, Lv,
given by the scene builder). Waypoints are (x, y, height above the ground under the first waypoint), in flight order.

    lawn     serpentine: lines along u every `line` m, a waypoint every `wp` m, centred on the area; `part` < 1 flies
             only over the first part of the area along u (part 0.5: half of the scene); `along` "v": lines along v;
             `flip`: the first line is flown backwards; `shift`: the waypoints are moved by this along the lines [m]
    circle   closed orbit centred on the area, radius = `radius` x the short side of the serpentine over the whole
             area (1/3, the flight of Viet and Romero), a waypoint every `wp` m of arc
    route    polyline through the given vertices (x, y in the scene frame, closed if the last vertex equals the first),
             a waypoint every `wp` m along every segment, corners kept: a street flown at its own height
The parameters of every trajectory are in configs/scenarios.json. Where the ground has an irregular outline or some
buildings reach the flight height, go_around keeps the flight over the free ground.
"""
import numpy as np


def lawn(area, alt=20.0, line=20.0, wp=10.0, part=1.0, along="u", flip=False, shift=0.0):
    o, u, v, Lu, Lv = area["o"], area["u"], area["v"], area["Lu"] * part, area["Lv"]
    if along == "v":
        u, v, Lu, Lv = v, u, Lv, Lu
    n_lines, n_pts = int(np.floor(Lv / line)) + 1, int(np.floor(Lu / wp)) + 1
    su = (Lu - (n_pts - 1) * wp) / 2 + shift
    sv = (Lv - (n_lines - 1) * line) / 2
    pts = []
    for i in range(n_lines):
        for j in (range(n_pts) if (i % 2 == 0) != flip else range(n_pts - 1, -1, -1)):
            p = o + (su + j * wp) * u + (sv + i * line) * v
            pts.append((p[0], p[1], alt))
    return np.array(pts)


def circle(area, alt=20.0, wp=10.0, radius=1 / 3, line=20.0):
    full = lawn(area, alt, line, 10.0)[:, :2] - area["o"]
    B = np.stack([area["u"], area["v"]])                        # rows: u, v
    q = full @ B.T                                              # serpentine in the area axes
    lo, hi = q.min(0), q.max(0)
    c, r = area["o"] + ((lo + hi) / 2) @ B, (hi - lo).min() * radius
    n = max(int(round(2 * np.pi * r / wp)), 8)
    a = np.arange(n) * 2 * np.pi / n
    return np.c_[c[0] + r * np.cos(a), c[1] + r * np.sin(a), np.full(n, alt)]


def route(area, alt=20.0, wp=10.0, route=None):
    R = np.asarray(route, float)
    if R.ndim != 2 or R.shape[1] != 2 or len(R) < 2:
        raise ValueError("route: at least two (x, y) vertices")
    pts = [R[0]]
    for a, b in zip(R[:-1], R[1:]):
        n = max(int(np.ceil(np.linalg.norm(b - a) / wp - 1e-9)), 1)
        pts.extend(a + (b - a) * (np.arange(1, n + 1) / n)[:, None])
    P = np.array(pts)
    if np.allclose(R[0], R[-1]):                                # closed route: no double first waypoint
        P = P[:-1]
    return np.c_[P, np.full(len(P), alt)]


def shortest(free):
    """Function (a, b) -> vertices of the shortest way from a to b inside the polygon free."""
    from scipy.sparse.csgraph import dijkstra
    from shapely.geometry import LineString
    from shapely.prepared import prep
    parts = getattr(free, "geoms", [free])
    P = np.array([c for g in parts for r in [g.exterior, *g.interiors] for c in r.coords[:-1]])
    ok = prep(free.buffer(0.01))
    sees = lambda a, b: ok.contains(LineString([a, b]))
    n = len(P)
    D = np.zeros((n + 2, n + 2))                                # 0: no edge
    for i in range(n):
        for j in range(i):
            if sees(P[i], P[j]):
                D[i, j] = D[j, i] = np.linalg.norm(P[i] - P[j])

    def way(a, b):
        if sees(a, b):
            return np.array([a, b])
        Q, E = np.vstack([P, a, b]), D.copy()
        for k in (n, n + 1):
            for i in range(n):
                if sees(Q[k], P[i]):
                    E[k, i] = E[i, k] = max(np.linalg.norm(Q[k] - P[i]), 1e-9)
        d, prev = dijkstra(E, indices=n, return_predecessors=True)
        if not np.isfinite(d[n + 1]):
            raise ValueError("go_around: the free ground is not connected")
        k = [n + 1]
        while k[-1] != n:
            k.append(prev[k[-1]])
        return Q[k[::-1]]
    return way


def go_around(W, free, wp, closed=False):
    """Flight W kept inside free (shapely geometry), in the same order: the waypoints outside it are dropped and where the
    straight way to the next one leaves free it is replaced by the shortest way inside, with a waypoint about every wp m."""
    from shapely.geometry import LineString, Point
    from shapely.prepared import prep
    ok = prep(free)
    keep = np.array([ok.contains(Point(p)) for p in W[:, :2]])
    P = W[keep, :2]
    if keep.all() and ok.contains(LineString(np.r_[P, P[:1]] if closed else P)):
        return W
    way, out = None, [P[0]]
    for a, b in zip(P, np.r_[P[1:], P[:1]] if closed else P[1:]):
        if ok.contains(LineString([a, b])):
            out.append(b)
            continue
        way = way or shortest(free)
        R = way(a, b)
        for p, q in zip(R[:-1], R[1:]):
            n = max(int(round(np.linalg.norm(q - p) / wp)), 1)
            out.extend(p + (q - p) * (np.arange(1, n + 1) / n)[:, None])
    if closed:
        out.pop()
    return np.c_[np.array(out), np.full(len(out), W[0, 2])]


KINDS = dict(lawn=lawn, circle=circle, route=route)


def waypoints(area, kind, **params):
    return KINDS[kind](area, **params)
