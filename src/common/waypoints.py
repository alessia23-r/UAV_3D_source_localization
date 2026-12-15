"""
Subsets of the waypoints of a trajectory, the same for MUSIC4 (src/music/run.py), charting
(src/charting/common/train.py, config key "waypoints") and the notebooks. The other waypoints are switched off:
their links are not used at all (charting: their rows are removed, not only masked).

    all             every waypoint
    half_right      the waypoints with x larger than the centre of the trajectory (right half of the circle)
    lawn<L>x<S>     on the serpentine, always flown with lines along y: one line every L m and one waypoint every S m along it
                    (lawn20x20, lawn20x10, ...), L and S multiples of the dense grid
    first<k>        the first k waypoints of lawn20x20 flown from the north west corner (ablation on the length of the
                    flight)
    thin<k>         ablation on the number of waypoints, spread evenly: the nodes of the 20 m grid of the serpentine halved
                    k times, nested (thin1 a checkerboard of the grid, thin2 every other node along both axes, thin3 a
                    checkerboard of those, ...), in the order of lawn20x20; the detours around buildings are left out.
                    The levels go on while they keep more than 4 waypoints (thin_levels); with 4 the ablation ends on
                    the named subset corners
    street, ...     named subsets of a trajectory (subsets in configs/scenarios.json, e.g. street: the waypoints of the
                    serpentine that never fly over a building), in flight order; indices saved in the layout by
                    src/scene/layout.py, need the scenario

The kept waypoints stay in the flight order; when the kept arc crosses the first waypoint of the flight it is
rotated so that it is one continuous piece. The kept lines of a serpentine subset are flown again as a serpentine
(alternate direction, from the first line on the left), so consecutive waypoints are always neighbours (the GRU and LSTM
heads read the waypoints in this order).
"""
import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
WAYPOINTS = ("all", "half_right")
NAMED = sorted({k for t in json.loads((ROOT / "configs" / "scenarios.json").read_text())["trajectories"].values()
                for k in t.get("subsets", {})})
LAWN = re.compile(r"lawn(\d+(?:\.\d+)?)x(\d+(?:\.\d+)?)")
FIRST = re.compile(r"first(\d+)")
THIN = re.compile(r"thin(\d+)")


def check(which):
    """argparse type: a valid subset name."""
    if which in WAYPOINTS or which in NAMED or LAWN.fullmatch(which) or FIRST.fullmatch(which) or THIN.fullmatch(which):
        return which
    raise ValueError(f"waypoints {which!r}, expected one of {WAYPOINTS + tuple(NAMED)}, lawn<L>x<S>, first<k> or thin<k>")


def lawn_subset(q, line, step, tol=0.5, north_first=False):
    """Indices of the serpentine subset: lines every `line` m, waypoints every `step` m, flown as a serpentine. The lines
    run along y in every scene, whatever the order of the traced flight. Waypoints off the grid (urbandlr, around a building) stay with their line."""
    a, b = 1, 0                                                        # along the lines, across them
    on = lambda v, s: np.abs(v - s * np.round(v / s)) < tol
    u, c = q[:, a] - q[:, a].min(), q[:, b] - q[:, b].min()
    values, count = np.unique(c.round(1), return_counts=True)
    c = c - values[count > 2].min()                                    # the first line, not a lone waypoint
    val, cnt = np.unique(u.round(1), return_counts=True)
    u = u - val[cnt > 2].min()
    lines = [v for v in values[count > 2] - values[count > 2].min()]
    row = np.full(len(q), -1)
    for k, v in enumerate(lines):
        row[np.abs(c - v) < tol] = k
    pitch = min(np.diff(val[cnt > 2])) if (cnt > 2).sum() > 1 else step
    node = (row >= 0) & on(u, pitch)
    detour = np.zeros(len(q), bool)
    last = np.where(node, np.arange(len(q)), -1)
    last = np.maximum.accumulate(last)
    nxt = np.where(node, np.arange(len(q)), len(q))
    nxt = np.minimum.accumulate(nxt[::-1])[::-1]
    for i in np.flatnonzero(~node):
        if last[i] >= 0 and nxt[i] < len(q) and row[last[i]] == row[nxt[i]]:
            detour[i], row[i] = True, row[last[i]]
    out = []
    for k, v in enumerate(lines):
        if on(v, line):
            i = np.flatnonzero((row == k) & ((node & on(u, step)) | detour))
            if len(i):
                i = i if q[i[-1], a] >= q[i[0], a] else i[::-1]
                out.append(i if (len(out) % 2 == 0) != north_first else i[::-1])
    if not out:
        raise ValueError(f"lawn{line:g}x{step:g}: no waypoint on this grid")
    return np.concatenate(out)


def thin_subset(q, k, step=20.0, tol=0.5):
    """Indices of thin<k> (see the top of the file), in the order of lawn20x20."""
    q = np.asarray(q, float)
    base = lawn_subset(q, step, step)
    g = []
    for a in (0, 1):                                                   # grid coordinates from the first line, as lawn_subset
        v, n = np.unique(q[:, a].round(1), return_counts=True)
        g.append((q[:, a] - v[n > 2].min()) / step)
    col, row = (np.round(x).astype(int) for x in g)
    node = (np.abs(g[0] - col) * step < tol) & (np.abs(g[1] - row) * step < tol)
    m = 2 ** (k // 2)
    keep = node & (col % m == 0) & (row % m == 0)
    if k % 2:                                                          # checkerboard of the nodes kept so far
        keep &= ((col // m + row // m) % 2 == 0)
    return base[keep[base]]


def thin_levels(q):
    """The names thin1, thin2, ... of the levels with more than 4 waypoints."""
    out, k = [], 1
    while len(thin_subset(q, k)) > 4:
        out.append(f"thin{k}")
        k += 1
    return out


def named(q, which, scenario):
    """Indices of the named subset saved in the layout of the scenario (the same waypoints as q)."""
    if scenario is None:
        raise ValueError(f"waypoints {which!r} needs the scenario")
    scene, _, traj = scenario.partition("_")
    z = np.load(ROOT / "scenes" / scene / "layouts" / f"{traj}.npz")
    if which not in z.files:
        raise ValueError(f"{scenario}: no subset {which!r} in the layout (configs/scenarios.json)")
    if len(z["waypoints"]) != len(q) or not np.allclose(z["waypoints"][:, :2], q[:, :2], atol=1e-3):
        raise ValueError(f"{scenario}: the waypoints differ from the layout")
    return z[which].astype(int)


def select(q, which="all", scenario=None):
    """Indices of the kept waypoints, in the flight order along the kept arc. q: (W, 3) drone positions."""
    q = np.asarray(q, float)
    W = len(q)
    check(which)
    if which == "all":
        return np.arange(W)
    if which in NAMED:
        return named(q, which, scenario)
    m = FIRST.fullmatch(which)
    if m:
        return lawn_subset(q, 20.0, 20.0, north_first=True)[:int(m[1])]
    m = THIN.fullmatch(which)
    if m:
        return thin_subset(q, int(m[1]))
    m = LAWN.fullmatch(which)
    if m:
        return lawn_subset(q, float(m[1]), float(m[2]))
    keep = np.flatnonzero(q[:, 0] > q[:, 0].mean())                    # half_right
    gaps = np.flatnonzero(np.diff(keep) > 1)
    if len(gaps) == 1 and keep[0] == 0 and keep[-1] == W - 1:          # arc across the start of the flight
        keep = np.r_[keep[gaps[0] + 1:], keep[:gaps[0] + 1]]
    return keep


def subset_rec(rec, keep):
    """The record of src/charting/common/data.load_received with only the kept waypoints (same sources)."""
    out = dict(rec)
    for k in ("row", "mask", "snr", "lhat"):
        out[k] = rec[k][:, keep]
    out["q"], out["W"], out["keep"], out["W_all"] = rec["q"][keep], len(keep), np.asarray(keep), rec["W"]
    return out
