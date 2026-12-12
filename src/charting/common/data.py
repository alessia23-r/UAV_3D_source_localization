"""
Common part of the input of both charting pipelines (csi and feat): what is read from the received file,
the same file, split and usable rule as MUSIC (src/receiver/make_received.py, src/common/split.py).

One sample = one source: a matrix with one row per waypoint, always in the flight order, rows of the waypoints
that are not usable (detection and SNR > eta, the rule of the receiver) set to zero, plus the mask of the
usable waypoints. What a row holds is decided by the pipeline (src/charting/csi/input.py, feat/input.py).
The matrices are written once to data/inputs/<scenario>_<tag>.npy (float32, memory mapped). With a part of the waypoints
(config "waypoints") this file is used if it is there, otherwise a smaller one is written with those waypoints only,
<scenario>_<tag>_<waypoints>.npy; both give the same input, and they can be deleted and written again at any time.

Transmit power: the received file of another power (make_received.py --p-tx) gives the files
<scenario>_P<p>_<tag>...npy; the default power (20 dBm) keeps the names above. mix() puts together, source by source,
the inputs of several powers (training with sources at different powers, src/charting/common/power.py).
"""
import os
import socket
from pathlib import Path

import numpy as np

from src.common.config import NOISE_FIGURE_DB, P_TX_DBM
from src.common.split import split_sources
from src.receiver.make_received import open_received

ROOT = Path(__file__).resolve().parents[3]
CACHE = ROOT / "data" / "inputs"


def load_received(scenario, nf_db=NOISE_FIGURE_DB, p_tx_dbm=P_TX_DBM):
    """Everything charting needs from the received file, per source and waypoint (h_hat stays lazy)."""
    z = open_received(scenario, p_tx_dbm=p_tx_dbm, nf_db=nf_db)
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
                eta=float(z["eta_db"]), split=split_sources(S), p_tx=float(p_tx_dbm))


def power_tag(rec):
    """'' at the default power, '_P<p>' otherwise (names of the input files)."""
    p = rec.get("p_tx", P_TX_DBM)
    return "" if p == P_TX_DBM else f"_P{p:g}"


def whole(rec, keep):
    """True when keep (waypoints in flight order, None: all) has every waypoint."""
    return keep is None or len(keep) == rec["W"]


def matrix_file(rec, scenario, tag, keep=None, name=None):
    """File of the input matrix and if it has every waypoint."""
    sc = scenario + power_tag(rec)
    f = CACHE / f"{sc}_{tag}.npy"
    return (f, True) if whole(rec, keep) or f.exists() else (CACHE / f"{sc}_{tag}_{name}.npy", False)


def cached_matrix(rec, scenario, tag, D, fill, rebuild=False, chunk=8192, keep=None, name=None):
    """X float32 memory map, (S, W, D) or (S, len(keep), D), zeros where the waypoint is not usable, and the columns of
    the kept waypoints in it (keep: their indices, name: their name in the config).
    fill(h, s, w) -> (n, D): rows from the LS taps h (n, 16, L) of the usable links of sources s, waypoints w."""
    CACHE.mkdir(parents=True, exist_ok=True)
    f, every = matrix_file(rec, scenario, tag, keep, name)
    way = np.arange(rec["W"]) if every else np.asarray(keep)
    cols = np.arange(len(way)) if not every or keep is None else np.asarray(keep)
    shape = (rec["S"], len(way), D)
    if rebuild or not f.exists():
        s_u, c_u = np.nonzero(rec["mask"][:, way])
        w_u = way[c_u]
        links = rec["row"][s_u, w_u]
        H = rec["file"]["h_hat"]
        tmp = f.with_suffix(f".{socket.gethostname()}_{os.getpid()}.tmp.npy")      # two jobs never write the same file
        X = np.lib.format.open_memmap(tmp, "w+", np.float32, shape)
        for i in range(0, len(links), chunk):
            sl = slice(i, i + chunk)
            X[s_u[sl], c_u[sl]] = fill(H[links[sl]], s_u[sl], w_u[sl])
        X.flush()
        del X
        tmp.rename(f)
    X = np.load(f, mmap_mode="r")
    if X.shape != shape:
        raise ValueError(f"{f}: {X.shape} instead of {shape}, made with another layout: delete it")
    return X, cols


def mix(Xs, colss, masks, scales, choice, f, chunk=1024):
    """Source s takes its rows, mask and scale from power choice[s]. One entry per power: Xs the input matrices, colss
    the columns of the kept waypoints in them, masks (S, kept), scales (S,) or all None. The matrix has only the kept
    waypoints, in their order (its columns: 0, 1, ...); it is written to f (float32, memory mapped) if it is not there.
    Returns X, mask, scale."""
    S, W, D = Xs[0].shape[0], masks[0].shape[1], Xs[0].shape[2]
    if not f.exists():
        tmp = f.with_suffix(f".{socket.gethostname()}_{os.getpid()}.tmp.npy")
        X = np.lib.format.open_memmap(tmp, "w+", np.float32, (S, W, D))
        for i in range(0, S, chunk):
            c = choice[i:i + chunk]
            X[i:i + chunk] = np.stack([np.asarray(x[i:i + chunk])[:, cols] for x, cols in zip(Xs, colss)])[c, np.arange(len(c))]
        X.flush()
        del X
        tmp.rename(f)
    X = np.load(f, mmap_mode="r")
    if X.shape != (S, W, D):
        raise ValueError(f"{f}: {X.shape} instead of {(S, W, D)}: delete it")
    mask = np.stack(masks)[choice, np.arange(S)]
    scale = None if scales[0] is None else np.stack(scales)[choice, np.arange(S)]
    return X, mask, scale


def link_energy(rec, tap_scale=None, chunk=8192, keep=None):
    """Energy of the LS taps (divided by tap_scale if given) of every usable link summed per source (S,), over the
    waypoints in keep (None: all)."""
    mask = rec["mask"]
    if keep is not None:
        mask = np.zeros_like(mask)
        mask[:, keep] = rec["mask"][:, keep]
    s_u, w_u = np.nonzero(mask)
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
