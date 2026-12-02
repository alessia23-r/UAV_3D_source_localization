"""
Physical link quantities from the discrete time channel. The gain G is the tap
energy averaged over the antennas, which by Parseval equals the band averaged
|H(f)|^2, so it already includes the interference between close paths.
These are simulator quantities: the drone never sees them, it uses the SNR it
estimates from its own samples (src/receiver).
"""
import numpy as np

from src.common.config import P_TX_DBM, NOISE_FLOOR_W


def gain_from_taps(h):
    """Channel gain G from taps h (n_ant, n_taps), linear."""
    return float(np.sum(np.mean(np.abs(np.asarray(h)) ** 2, axis=0)))


def tx_power_w(p_tx_dbm=P_TX_DBM):
    return 10.0 ** ((p_tx_dbm - 30.0) / 10.0)


def true_snr_db(rx_gain, p_tx_dbm=P_TX_DBM, noise_w=NOISE_FLOOR_W):
    """True link SNR [dB] = P_tx G / kTBF, minus infinity where the link is silent."""
    p = tx_power_w(p_tx_dbm) * np.atleast_1d(np.asarray(rx_gain, float))
    out = np.full(p.shape, -np.inf)
    out[p > 0] = 10.0 * np.log10(p[p > 0] / noise_w)
    return out


def is_los(path_ninter):
    """True where a direct path (zero interactions) exists, shape (N,)."""
    pn = np.asarray(path_ninter, float)
    return np.any(np.isfinite(pn) & (pn == 0), axis=1)


def classify(path_ninter, num_paths):
    """Label per link: LOS, NLOS or silent."""
    num_paths = np.asarray(num_paths)
    labels = np.full(len(num_paths), "silent", dtype=object)
    labels[num_paths > 0] = "NLOS"
    labels[is_los(path_ninter)] = "LOS"
    return labels