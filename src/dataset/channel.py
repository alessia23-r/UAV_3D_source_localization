"""
From the paths traced by Sionna to the received IQ of one link, in four steps:
remove the duplicate copies of the same specular reflection (merge_paths),
build the discrete time channel h[a, l] = sum_i a_i sinc(l - B tau_i) with
absolute delays, drop the taps after the last lag the 256 sample window can
hold, and convolve with the Zadoff-Chu preamble. Transmit power and noise are
not applied here: the receiver adds both.
"""
import numpy as np

from src.common.config import (SAMPLE_RATE, ZC_LENGTH, ZC_ROOT, IQ_LEN, L_MIN, L_GUARD,
                               L_MAX_WINDOW, LAMBDA)
from src.common.physics import gain_from_taps
from src.dataset.merge_paths import merged_cir, taps_from_cir

N_KEEP = L_MAX_WINDOW - L_MIN + 1    # taps from lag -6 to lag 117


def zc_preamble(length=ZC_LENGTH, root=ZC_ROOT):
    """Zadoff-Chu sequence of odd length."""
    n = np.arange(length)
    return np.exp(-1j * np.pi * root * n * (n + 1) / length)


def path_info(a, tau, interactions):
    """Number of paths, then power, delay and number of interactions of each path,
    sorted by decreasing power (path 0 is the strongest)."""
    a = np.asarray(a)[0, :, 0, 0, :, 0]
    tau = np.asarray(tau)[0, 0, :]
    power = np.mean(np.abs(a) ** 2, axis=0)
    inter = np.squeeze(np.asarray(interactions))
    inter = inter.reshape(inter.shape[0], -1) if inter.ndim > 1 else inter.reshape(-1, 1)
    ninter = np.sum(inter != 0, axis=0).astype(float)
    order = np.argsort(-power)
    return a.shape[1], power[order], tau[order], ninter[order]


def taps_to_iq(h, preamble, iq_len=IQ_LEN):
    """Received window y[a, n] = sum_l h[a, l] x[n - l], lag 0 on sample 0, zero padded to iq_len."""
    assert h.shape[1] <= N_KEEP, "taps beyond the capture window"
    full = np.array([np.convolve(preamble, h[m]) for m in range(h.shape[0])])
    y = np.zeros((h.shape[0], iq_len), dtype=complex)
    end = min(full.shape[1], -L_MIN + iq_len)
    y[:, :end + L_MIN] = full[:, -L_MIN:end]
    return y


def link_iq(paths, tx_pos, rx_pos, preamble):
    """Clean IQ and metadata of one link from its Sionna paths."""
    a, tau, inter, _ = merged_cir(paths, tx_pos, rx_pos, LAMBDA, normalize_delays=True)
    a_abs, tau_abs, _, _ = merged_cir(paths, tx_pos, rx_pos, LAMBDA, normalize_delays=False)
    n_paths, p_power, p_delay, p_ninter = path_info(a, tau, inter)
    n_ant = np.asarray(a).shape[1]
    t = np.asarray(tau_abs).ravel()
    t = t[np.isfinite(t) & (t >= 0)]
    if n_paths == 0 or t.size == 0:
        return dict(iq=np.zeros((n_ant, IQ_LEN), complex), num_paths=0, path_power=p_power,
                    path_delays=p_delay, path_ninter=p_ninter, rx_gain=0.0, toa=np.nan, dropped=0.0)

    l_max = int(np.ceil(t.max() * SAMPLE_RATE)) + L_GUARD
    h = taps_from_cir(a_abs, tau_abs, L_MIN, l_max, SAMPLE_RATE)
    gain = gain_from_taps(h[:, :N_KEEP])           # observed taps only; datasets before 20/11: rx_gain * (1 - dropped)
    energy = float(np.sum(np.abs(h) ** 2))
    dropped = float(np.sum(np.abs(h[:, N_KEEP:]) ** 2)) / energy if h.shape[1] > N_KEEP and energy > 0 else 0.0
    iq = taps_to_iq(h[:, :N_KEEP], preamble)
    return dict(iq=iq, num_paths=n_paths, path_power=p_power, path_delays=p_delay,
                path_ninter=p_ninter, rx_gain=gain, toa=float(t.min()), dropped=dropped)