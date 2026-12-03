"""
Subsets of the waypoints of a trajectory, the same for MUSIC4 (src/music/run.py), charting
(src/charting/common/train.py, config key "waypoints") and the notebooks. The other waypoints are switched off:
their links are not used at all (charting: their rows are removed, not only masked).

    all          every waypoint
    half_right   the waypoints with x larger than the centre of the trajectory (right half of the circle)

The kept waypoints stay in the flight order; when the kept arc crosses the first waypoint of the flight it is
rotated so that it is one continuous piece (the GRU and LSTM heads read the waypoints in this order).
"""
import numpy as np

WAYPOINTS = ("all", "half_right")


def select(q, which="all"):
    """Indices of the kept waypoints, in the flight order along the kept arc. q: (W, 3) drone positions."""
    q = np.asarray(q, float)
    W = len(q)
    if which == "all":
        return np.arange(W)
    if which == "half_right":
        keep = np.flatnonzero(q[:, 0] > q[:, 0].mean())
    else:
        raise ValueError(f"waypoints {which!r}, expected one of {WAYPOINTS}")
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
