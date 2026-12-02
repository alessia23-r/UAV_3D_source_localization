"""
Common part of the input of both charting pipelines (csi and feat): what is read from the received file,
the same file, split and usable rule as MUSIC (src/receiver/make_received.py, src/common/split.py).

One sample = one source: a matrix with one row per waypoint, always in the flight order, rows of the waypoints
that are not usable (detection and SNR > eta, the rule of the receiver) set to zero, plus the mask of the
usable waypoints. What a row holds is decided by the pipeline (src/charting/csi/input.py, feat/input.py).
The matrices are written once to data/inputs/<scenario>_<tag>.npy (float32, memory mapped).
"""
from pathlib import Path

import numpy as np

from src.common.config import NOISE_FIGURE_DB
from src.common.split import split_sources
from src.receiver.make_received import out_path

ROOT = Path(__file__).resolve().parents[3]
CACHE = ROOT / "data" / "inputs"


def load_received(scenario, nf_db=NOISE_FIGURE_DB):
    """Everything charting needs from the received file, per source and waypoint (h_hat stays lazy)."""
    z = np.load(out_path(scenario, 1, nf_db=nf_db))
    s, w = z["source_idx"].astype(int), z["waypoint_idx"].astype(int)
    S, W = int(s.max()) + 1, int(w.max()) + 1
    row = -np.ones((S, W), int)
    row[s, w] = np.arange(len(s))
    mask = np.zeros((S, W), bool)
    mask[s, w] = z["usable"]
    snr = np.full((S, W), -np.inf)
    snr[s, w] = z["snr_db"]
    lhat = np.zeros((S, W), int)
    lhat[s, w] = z["l_hat"][:, 0]
    pos = np.zeros((S, 3))
    pos[s] = z["source_pos"]
    q = np.zeros((W, 3))
    q[w] = z["drone_pos"]
    return dict(file=z, S=S, W=W, row=row, mask=mask, snr=snr, lhat=lhat, pos=pos, q=q,
                eta=float(z["eta_db"]), split=split_sources(S))


def cached_matrix(rec, scenario, tag, D, fill, rebuild=False, chunk=8192):
    """(S, W, D) float32 memory map, zeros where the waypoint is not usable.
    fill(h, s, w) -> (n, D): rows from the LS taps h (n, 16, L) of the usable links of sources s, waypoints w."""
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"{scenario}_{tag}.npy"
    if f.exists() and not rebuild:
        return np.load(f, mmap_mode="r")
    s_u, w_u = np.nonzero(rec["mask"])
    links = rec["row"][s_u, w_u]
    H = rec["file"]["h_hat"]
    tmp = f.with_suffix(".tmp.npy")
    X = np.lib.format.open_memmap(tmp, "w+", np.float32, (rec["S"], rec["W"], D))
    for i in range(0, len(links), chunk):
        sl = slice(i, i + chunk)
        X[s_u[sl], w_u[sl]] = fill(H[links[sl]], s_u[sl], w_u[sl])
    X.flush()
    del X
    tmp.rename(f)
    return np.load(f, mmap_mode="r")


def link_energy(rec, tap_scale=None, chunk=8192):
    """Energy of the LS taps (divided by tap_scale if given) of every usable link summed per source (S,)."""
    s_u, w_u = np.nonzero(rec["mask"])
    links = rec["row"][s_u, w_u]
    H = rec["file"]["h_hat"]
    e = np.zeros(rec["S"])
    for i in range(0, len(links), chunk):
        h = H[links[i:i + chunk]]
        if tap_scale is not None:
            h = h / tap_scale
        np.add.at(e, s_u[i:i + chunk], (np.abs(h) ** 2).sum((1, 2)))
    return e


def los_matrix(scenario, S, W):
    """(S, W) True where the link has a direct path (0 interactions), from the ray tracing dataset."""
    z = np.load(ROOT / "data" / "datasets" / f"{scenario}.npz")
    pp, ni = z["path_power"], z["path_ninter"]
    los = np.zeros((S, W), bool)
    los[z["source_idx"].astype(int), z["waypoint_idx"].astype(int)] = ((np.isfinite(pp) & (pp > 0)) & (ni == 0)).any(1)
    return los
