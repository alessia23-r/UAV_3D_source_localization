"""
Subsets of the waypoints of a trajectory, the same for MUSIC4 (src/music/run.py), charting
(src/charting/common/train.py, config key "waypoints") and the notebooks. The other waypoints are switched off:
their links are not used at all (charting: their rows are removed, not only masked).

    all             every waypoint
    half_right      the waypoints with x larger than the centre of the trajectory (right half of the circle)
    lawn<L>x<S>     on the dense serpentine (lines along x): one line every L m and one waypoint every S m along it
                    (lawn20x20, lawn20x10, ...), L and S multiples of the dense grid
    street, ...     named subsets of a trajectory (subsets in configs/scenarios.json, e.g. street: the waypoints of the
                    serpentine that never fly over a building), in flight order; indices saved in the layout by
                    src/scene/layout.py, need the scenario

The kept waypoints stay in the flight order; when the kept arc crosses the first waypoint of the flight it is
rotated so that it is one continuous piece. The kept lines of a serpentine subset are flown again as a serpentine
(alternate direction, from the lowest line up), so consecutive waypoints are always neighbours (the GRU and LSTM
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


def check(which):
    """argparse type: a valid subset name."""
    if which in WAYPOINTS or which in NAMED or LAWN.fullmatch(which):
        return which
    raise ValueError(f"waypoints {which!r}, expected one of {WAYPOINTS + tuple(NAMED)} or lawn<L>x<S>")


def lawn_subset(q, line, step, tol=0.5):
    """Indices of the serpentine subset: lines every `line` m, waypoints every `step` m, flown as a serpentine."""
    on = lambda d, s: np.abs(d - s * np.round(d / s)) < tol
    dy, dx = q[:, 1] - q[:, 1].min(), q[:, 0] - q[:, 0].min()
    idx = np.flatnonzero(on(dy, line) & on(dx, step))
    if len(idx) == 0:
        raise ValueError(f"lawn{line:g}x{step:g}: no waypoint on this grid")
    rows = np.round(dy[idx] / line).astype(int)
    out = []
    for k, r in enumerate(np.unique(rows)):
        i = idx[rows == r]
        i = i[np.argsort(q[i, 0])]
        out.append(i if k % 2 == 0 else i[::-1])
    return np.concatenate(out)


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
