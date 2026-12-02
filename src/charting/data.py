"""
Input of channel charting, read from the same received file as MUSIC (src/receiver/make_received.py).

One sample = one source: a matrix with one row per waypoint, always in the flight order, rows of the
waypoints that are not usable (detection and SNR > eta, the rule of the receiver) set to zero, plus the
mask of the usable waypoints. The split of the sources is src/common/split.py, the same as MUSIC.

Input kinds (config "input"):
  csi   the LS taps h_hat of the receiver, 16 antennas x 124 taps, Re and Im -> 3968 numbers per row.
        align  "lhat": the taps are rotated so that the lag found by the preamble search of the receiver
                       (l_hat) is tap 0, as a real receiver cuts its window on the detected preamble;
               "none": taps as they come out of the receiver.
        phase  "ref":  the common phase is removed (strongest antenna at tap 0 is real and positive);
               "none": the random phase of the transmission is left in.
        power  "source": one norm per source over its usable waypoints (the transmit power is unknown,
                         the relative power between waypoints is kept); "none": absolute level.
  feat  covariance + aligned ADP of src/charting/features.py (2240 numbers per row).

The matrices are written once to data/inputs/<scenario>_<tag>.npy (float32, memory mapped).
"""
from pathlib import Path

import numpy as np

from src.common.config import NOISE_FIGURE_DB
from src.common.split import split_sources
from src.receiver.make_received import out_path
from src.receiver.receiver import LAGS
from src.charting import features as FT

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "data" / "inputs"
N_ANT, N_TAPS = 16, LAGS.size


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
                eta=float(z["eta_db"]), random_tx=bool(z["random_tx"]) if "random_tx" in z.files else False,
                split=split_sources(S))


def csi_rows(h, lhat, align="lhat", phase="ref"):
    """h (n, 16, L) complex LS taps, lhat (n,) detected lags -> (n, 16, L) complex, aligned and phase fixed."""
    h = np.asarray(h)
    if align == "lhat":
        j = np.asarray(lhat) - LAGS[0]                                    # index of the detected lag
        idx = (j[:, None] + np.arange(h.shape[-1])) % h.shape[-1]
        h = np.take_along_axis(h, np.broadcast_to(idx[:, None, :], h.shape), axis=2)
    elif align != "none":
        raise ValueError(align)
    if phase == "ref":
        k = np.argmax((np.abs(h) ** 2).sum(1), axis=1)                    # strongest tap
        hk = h[np.arange(len(h)), :, k]                                    # (n, 16)
        a = np.argmax(np.abs(hk), axis=1)
        ref = hk[np.arange(len(h)), a]
        h = h * np.exp(-1j * np.angle(ref))[:, None, None]
    elif phase != "none":
        raise ValueError(phase)
    return h


def to_real(h):
    """(n, 16, L) complex -> (n, 2 * 16 * L) float32, [Re of all antennas and taps, Im of all]."""
    n = len(h)
    return np.concatenate([h.real.reshape(n, -1), h.imag.reshape(n, -1)], 1).astype(np.float32)


def input_tag(cfg):
    if cfg["kind"] == "feat":
        return "feat"
    return f"csi_{cfg.get('align', 'lhat')}_{cfg.get('phase', 'ref')}_{cfg.get('power', 'source')}"


def input_matrix(rec, scenario, cfg, rebuild=False, chunk=8192):
    """(S, W, D) float32 memory map of the input, zeros where the waypoint is not usable."""
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"{scenario}_{input_tag(cfg)}.npy"
    if f.exists() and not rebuild:
        return np.load(f, mmap_mode="r")
    S, W, mask = rec["S"], rec["W"], rec["mask"]
    s_u, w_u = np.nonzero(mask)
    links = rec["row"][s_u, w_u]
    H = rec["file"]["h_hat"]
    D = 2 * N_ANT * N_TAPS if cfg["kind"] == "csi" else FT.N_FEAT
    tmp = f.with_suffix(".tmp.npy")
    X = np.lib.format.open_memmap(tmp, "w+", np.float32, (S, W, D))
    if cfg["kind"] == "csi":
        nrm = np.ones(S)
        if cfg.get("power", "source") == "source":
            e = np.zeros(S)
            for i in range(0, len(links), chunk):
                np.add.at(e, s_u[i:i + chunk], (np.abs(H[links[i:i + chunk]]) ** 2).sum((1, 2)))
            nrm = np.sqrt(np.where(e > 0, e, 1.0))
        for i in range(0, len(links), chunk):
            sl = slice(i, i + chunk)
            h = csi_rows(H[links[sl]], rec["lhat"][s_u[sl], w_u[sl]], cfg.get("align", "lhat"), cfg.get("phase", "ref"))
            X[s_u[sl], w_u[sl]] = to_real(h / nrm[s_u[sl], None, None])
    elif cfg["kind"] == "feat":
        for i in range(0, len(links), chunk):
            sl = slice(i, i + chunk)
            X[s_u[sl], w_u[sl]] = FT.features(H[links[sl]])
    else:
        raise ValueError(cfg["kind"])
    X.flush()
    del X
    tmp.rename(f)
    return np.load(f, mmap_mode="r")


def los_matrix(scenario, S, W):
    """(S, W) True where the link has a direct path (0 interactions), from the ray tracing dataset."""
    z = np.load(ROOT / "data" / "datasets" / f"{scenario}.npz")
    pp, ni = z["path_power"], z["path_ninter"]
    los = np.zeros((S, W), bool)
    los[z["source_idx"].astype(int), z["waypoint_idx"].astype(int)] = ((np.isfinite(pp) & (pp > 0)) & (ni == 0)).any(1)
    return los
