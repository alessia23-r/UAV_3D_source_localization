"""
Receiver of the drone, shared by MUSIC and channel charting (system model,
sections 7.3 to 8.2). One acquisition of one link:
1. received window y = sqrt(P_tx) * clean IQ + thermal noise of power kTBF per sample;
2. least squares taps h_hat = X^+ y, with X the Toeplitz matrix of the preamble;
3. preamble search: the lag of the strongest tap, power summed over the antennas;
4. detection: the peak, divided by the noise variance of its tap, must exceed the
   threshold gamma that gives a false alarm probability PFA over the whole window;
5. estimated SNR from the 139 samples that start at that lag, noise power known.
Only quantities the drone can measure are used: no true delay, gain or SNR.
"""
import numpy as np
from scipy.special import gammainccinv

from src.common.config import ZC_LENGTH, IQ_LEN, L_MIN, N_ANT, NOISE_FLOOR_W, P_TX_DBM, PFA
from src.common.physics import tx_power_w
from src.dataset.channel import zc_preamble


def preamble_matrix(x, n_samples=IQ_LEN, l_min=L_MIN):
    """Toeplitz matrix X (n_samples x n_lags), X[n, l] = x[n - l], lags l_min .. n_samples - len(x)."""
    lags = np.arange(l_min, n_samples - len(x) + 1)
    X = np.zeros((n_samples, lags.size), dtype=complex)
    for j, l in enumerate(lags):
        n0, n1 = max(0, l), min(n_samples, l + len(x))
        X[n0:n1, j] = x[n0 - l:n1 - l]
    return X, lags


X_MAT, LAGS = preamble_matrix(zc_preamble())
X_PINV = np.linalg.pinv(X_MAT)                     # depends only on the preamble: computed once
TAP_NOISE = np.sum(np.abs(X_PINV) ** 2, axis=1)    # noise variance of each LS tap per unit noise power

# Under noise only, |h_hat_a[l]|^2 / (sigma^2 TAP_NOISE[l]) is exponential with mean 1, so the
# sum over the antennas is Gamma(N_ANT, 1). The lags are almost independent (ZC autocorrelation),
# so a false alarm PFA over the window needs a per lag probability 1 - (1 - PFA)^(1 / n_lags).
GAMMA_DET = float(gammainccinv(N_ANT, 1 - (1 - PFA) ** (1 / LAGS.size)))


def acquire(iq_clean, rng, p_tx_dbm=P_TX_DBM, noise_w=NOISE_FLOOR_W, random_tx=False):
    """One received window (n_ant, IQ_LEN): signal at power P_tx plus complex white noise.
    With random_tx the transmission is a new one: random initial phase and random start time,
    an integer shift that keeps the whole signal inside the window."""
    y = np.sqrt(tx_power_w(p_tx_dbm)) * np.asarray(iq_clean, complex)
    if random_tx and np.any(y):
        pw = np.sum(np.abs(y) ** 2, axis=0)
        on = np.nonzero(pw > 1e-6 * pw.max())[0]
        shift = int(rng.integers(-on[0], y.shape[1] - 1 - on[-1] + 1))
        y = np.exp(1j * rng.uniform(0, 2 * np.pi)) * np.roll(y, shift, axis=1)
    v = rng.standard_normal(y.shape) + 1j * rng.standard_normal(y.shape)
    return y + np.sqrt(noise_w / 2) * v


def process(y, noise_w=NOISE_FLOOR_W, eta_db=None):
    """LS taps, preamble start, detection, preamble segment and estimated SNR [dB] of one window.
    usable = detected and SNR above eta: the rule both methods use to keep a measurement."""
    h_hat = np.einsum("lt,at->al", X_PINV, y)                      # (n_ant, 124)
    power = np.sum(np.abs(h_hat) ** 2, axis=0)
    j = int(np.argmax(power))
    l_hat = int(LAGS[j])
    t_det = float(power[j] / (noise_w * TAP_NOISE[j]))
    start = int(np.clip(l_hat, 0, y.shape[-1] - ZC_LENGTH))
    seg = y[:, start:start + ZC_LENGTH]
    p = float(np.mean(np.abs(seg) ** 2))
    snr_db = 10 * np.log10((p - noise_w) / noise_w) if p > noise_w else -np.inf
    detected = t_det > GAMMA_DET
    return dict(h_hat=h_hat, l_hat=l_hat, seg=seg, snr_db=snr_db, t_det=t_det,
                detected=detected, usable=None if eta_db is None else bool(detected and snr_db > eta_db))