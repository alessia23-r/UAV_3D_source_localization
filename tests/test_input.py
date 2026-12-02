"""csi pipeline input: after the alignment on the preamble found by the receiver and the phase reference, the
row does not depend on when the transmission started nor on its phase (as for a real receiver). Two
transmissions of the same channel with different start time and phase (random_tx, very low noise) must give
the same normalised input row (up to the whitening of eq. 18, which scales the taps by at most 2%, so a few
1e-5 at most)."""
import numpy as np

from src.charting.csi.input import csi_rows, to_real
from src.common.config import IQ_LEN, L_MIN
from src.dataset.channel import zc_preamble
from src.receiver.receiver import acquire, process

rng = np.random.default_rng(0)


def channel_iq(delay=20):
    """Clean IQ (16, IQ_LEN) of a 3 path channel: direct path at `delay` samples, two echoes."""
    x = zc_preamble()
    a = (1 + 0.1 * np.arange(16)) * np.exp(1j * np.pi * np.arange(16) * 0.3)   # different gains per antenna
    h = np.zeros((16, 40), complex)
    h[:, 0], h[:, 3], h[:, 9] = 1.0 * a, 0.5 * a.conj(), 0.2
    y = np.zeros((16, IQ_LEN), complex)
    for l in range(h.shape[1]):
        n = len(x)
        y[:, delay + l:delay + l + n] += h[:, [l]] * x[None, :min(n, IQ_LEN - delay - l)]
    return y * 1e-4


def received(iq, seed):
    out = process(acquire(iq, np.random.default_rng(seed), p_tx_dbm=20.0, noise_w=1e-30, random_tx=True), noise_w=1e-30)
    return out["h_hat"], out["l_hat"]


def norm(v):
    return v / np.linalg.norm(v)


def test_random_tx_changes_raw_csi():
    iq = channel_iq()
    (h1, l1), (h2, l2) = received(iq, 1), received(iq, 2)
    assert l1 != l2 or not np.allclose(h1, h2)


def test_aligned_csi_is_invariant():
    iq = channel_iq()
    rows = []
    for seed in range(5):
        h, l = received(iq, seed)
        rows.append(norm(to_real(csi_rows(h[None], np.array([l])))[0]))
    for r in rows[1:]:
        assert np.abs(r - rows[0]).max() < 1e-3


def test_detected_lag_is_the_strongest_tap():
    h, l = received(channel_iq(30), 3)
    assert np.argmax((np.abs(h) ** 2).sum(0)) == l - L_MIN
