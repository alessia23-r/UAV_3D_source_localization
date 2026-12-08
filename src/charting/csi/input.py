"""
Input of the csi pipeline: the whole CSI, the LS taps h_hat of the receiver (16 antennas x 124 taps),
Re and Im -> 3968 numbers per row. Same steps as the CSI feature of the system model (section 5), without
taking second order quantities:
  whiten "tap":  every tap divided by its relative LS noise scale (eq. 18), so that the noise level is the same on
                 all taps and the circular alignment leaves no trace of the original tap position; "none".
  align  "lhat": taps rotated so that the lag found by the preamble search of the receiver (l_hat) is tap 0,
                 as a real receiver cuts its window on the detected preamble; "none": as they come out.
  phase  "ref":  common phase removed (strongest antenna at the strongest tap real and positive); "none".
  power  "source": one norm per source over its usable waypoints, only those of the flight in use (the relative power between waypoints is
                   kept, the level of the transmission is not used); "none": absolute level.
"""
import numpy as np

from src.charting.common.data import cached_matrix, link_energy, matrix_file, whole
from src.receiver.receiver import LAGS, TAP_NOISE

N_ANT, N_TAPS = 16, LAGS.size
D = 2 * N_ANT * N_TAPS
TAP_STD = np.sqrt(TAP_NOISE) / np.median(np.sqrt(TAP_NOISE))         # relative noise scale of every tap (eq. 18)


def csi_rows(h, lhat, align="lhat", phase="ref", whiten="tap"):
    """h (n, 16, L) complex LS taps, lhat (n,) detected lags -> (n, 16, L) complex: whitened, aligned, phase fixed."""
    h = np.asarray(h)
    if whiten == "tap":
        h = h / TAP_STD
    elif whiten != "none":
        raise ValueError(whiten)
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


def build(rec, scenario, cfg, rebuild=False, keep=None, name=None, chunk=256):
    """X, columns of the kept waypoints, factor per source: when a part of the waypoints is read from the file with all of
    them, it makes the norm of the kept ones 1 (the drone does not know the power at waypoints it never visits)."""
    whiten, align = cfg.get("whiten", "tap"), cfg.get("align", "lhat")
    phase, power = cfg.get("phase", "ref"), cfg.get("power", "source")
    scale = TAP_STD if whiten == "tap" else None
    tag = f"csi_{whiten}_{align}_{phase}_{power}"
    f, every = matrix_file(rec, scenario, tag, keep, name)
    nrm = np.ones(rec["S"])
    if power == "source" and (rebuild or not f.exists()):
        nrm = np.sqrt(np.maximum(link_energy(rec, scale, keep=None if every else keep), 1e-300))

    def fill(h, s, w):
        return to_real(csi_rows(h, rec["lhat"][s, w], align, phase, whiten) / nrm[s, None, None])

    X, cols = cached_matrix(rec, scenario, tag, D, fill, rebuild, keep=keep, name=name)
    if power != "source" or not every or whole(rec, keep):
        return X, cols, None
    e = np.concatenate([(np.asarray(X[i:i + chunk])[:, cols].astype(np.float64) ** 2).sum((1, 2))
                        for i in range(0, len(X), chunk)])
    return X, cols, np.where(e > 0, 1 / np.sqrt(np.maximum(e, 1e-300)), 0).astype(np.float32)
