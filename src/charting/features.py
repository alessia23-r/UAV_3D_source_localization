"""
features.py

Input of every charting network and of kNN fingerprinting: cov+adp_align (system model, section 11).

From the LS taps h (16 antennas x 124 taps) of one acquisition:
  whitening   every tap divided by the std of its own LS noise (row norms of X^+, relative to their median)
  cov         R = sum_l h_w[:, l] h_w[:, l]^H, divided by its trace,
              f = [diag R, sqrt2 Re R_ab, sqrt2 Im R_ab] (a < b)                                       (256)
  adp         |B^H h_w[:, l]| with the 16 DFT beams B = F4 x F4, shifted circularly so that the strongest
              tap (sum over the antennas of |h|^2, the same search as the receiver) goes to index 0,
              unit Frobenius norm                                                                     (16 x 124)

With N acquisitions (N > 1) the second order terms are summed over the acquisitions before the
normalization: R = sum_n R_n and P = sum_n |B^H h_w,n|^2 (each acquisition aligned on its own strongest
tap), adp = sqrt(P). With N = 1 this is exactly the feature of one acquisition.

Use:
    acc = Accumulator(n_links)               # once
    acc.add(idx, H)                           # H (b, 16, L) taps of the links idx, any number of times
    F = acc.features()                        # (n_links, 2240) float32
or, for one acquisition per link, features(H).
"""
import numpy as np

from src.receiver.receiver import TAP_NOISE

N_ANT, N_BEAMS = 16, 16
N_COV = 256
TAP_STD = np.sqrt(TAP_NOISE) / np.median(np.sqrt(TAP_NOISE))          # (L,) relative std of the LS noise
N_TAPS = TAP_STD.size
N_ADP = N_BEAMS * N_TAPS
N_FEAT = N_COV + N_ADP


def beam_matrix():
    F = np.fft.fft(np.eye(4)) / 2.0
    return np.kron(F, F)                                                # (16, 16)


BH = beam_matrix().conj().T
IU = np.triu_indices(N_ANT, k=1)


def second_order(H):
    """H (b, 16, L) complex -> R (b, 16, 16) complex128, P (b, 16, L) aligned beam power."""
    H = np.asarray(H)
    peak = np.argmax(np.sum(np.abs(H) ** 2, axis=1), axis=1)            # strongest tap, as the receiver
    Hw = H / TAP_STD
    R = np.einsum("nal,nbl->nab", Hw, Hw.conj()).astype(np.complex128)
    A = np.einsum("ka,nal->nkl", BH, Hw)
    A = A.real ** 2 + A.imag ** 2
    L = H.shape[-1]
    idx = (peak[:, None] + np.arange(L)) % L                            # circular shift, peak -> 0
    P = np.take_along_axis(A, np.broadcast_to(idx[:, None, :], A.shape), axis=2)
    return R, P


def normalize(R, P):
    """Summed R and P -> cov+adp_align (b, 2240) float32."""
    tr = np.real(np.einsum("naa->n", R))
    R = R / np.where(tr > 0, tr, 1.0)[:, None, None]
    off = R[:, IU[0], IU[1]] * np.sqrt(2.0)
    cov = np.concatenate([np.real(np.einsum("naa->na", R)), off.real, off.imag], axis=1)
    A = np.sqrt(P)
    nrm = np.linalg.norm(A.reshape(len(A), -1), axis=1)
    A = A / np.where(nrm > 0, nrm, 1.0)[:, None, None]
    return np.concatenate([cov, A.reshape(len(A), -1)], axis=1).astype(np.float32)


def features(H, chunk=4096):
    """One acquisition per link: H (n, 16, L) -> (n, 2240)."""
    out = np.empty((len(H), N_FEAT), np.float32)
    for i in range(0, len(H), chunk):
        out[i:i + chunk] = normalize(*second_order(H[i:i + chunk]))
    return out


class Accumulator:
    """Sums of R and P over several acquisitions of every link."""

    def __init__(self, n_links):
        self.R = np.zeros((n_links, N_ANT, N_ANT), np.complex128)
        self.P = np.zeros((n_links, N_BEAMS, N_TAPS), np.float64)

    def add(self, idx, H):
        R, P = second_order(H)
        self.R[idx] += R
        self.P[idx] += P

    def features(self, chunk=8192):
        n = len(self.R)
        out = np.empty((n, N_FEAT), np.float32)
        for i in range(0, n, chunk):
            out[i:i + chunk] = normalize(self.R[i:i + chunk], self.P[i:i + chunk])
        return out
