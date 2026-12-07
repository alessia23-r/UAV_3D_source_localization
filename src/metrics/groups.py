"""
Groups of sources for the NLoS study, the same for MUSIC4 and charting (src/charting/common/evaluate.py,
notebooks/preliminary/preliminary_results.ipynb). A source is described by

  los4        how many of its 4 strongest usable waypoints (the ones MUSIC4 uses) have a direct path
              ("4", "3", "2", "1", "0"), or "<4" if it has fewer than 4 usable waypoints (MUSIC4 cannot localize it)
  n_usable    number of usable waypoints (detection and SNR > eta, the rule of the receiver)
  usable_bin  n_usable in bins: 0, 1-3, 4-6, 7-10, 11-15, 16-W

The direct path comes from the ray tracing dataset (src/charting/common/data.py, los_matrix).
"""
import numpy as np

from src.charting.common.data import load_received, los_matrix

LOS_KEYS = ["4", "3", "2", "1", "0", "<4"]


def usable_bins(W):
    return [("0", 0, 0), ("1-3", 1, 3), ("4-6", 4, 6), ("7-10", 7, 10), ("11-15", 11, 15), (f"16-{W}", 16, W)]


def source_groups(scenario, which="val", rec=None, los=None):
    """Groups of the sources of one set (val or test); rec and los can be given to avoid reading them again."""
    rec = load_received(scenario) if rec is None else rec
    los = los_matrix(scenario, rec["S"], rec["W"]) if los is None else los
    ev = np.asarray(rec["split"][which])
    mask, snr, eta = rec["mask"], rec["snr"], rec["eta"]
    g4, nu = [], []
    for s in ev:
        ok = np.flatnonzero(mask[s] & (snr[s] > eta))
        g4.append("<4" if len(ok) < 4 else str(int(los[s, ok[np.argsort(-snr[s, ok])[:4]]].sum())))
        nu.append(int(mask[s].sum()))
    bins = usable_bins(rec["W"])
    ub = [next(b for b, lo, hi in bins if lo <= n <= hi) for n in nu]
    return dict(ids=ev, los4=np.array(g4), n_usable=np.array(nu), usable_bin=np.array(ub),
                bin_keys=[b[0] for b in bins])
