"""
MUSIC direction of arrival for one waypoint (system model, sections 10.1 and 10.2).
The spatial covariance is the average of y y^H over the preamble samples: the
phase, start time and value of the preamble are common to all antennas and
cancel in each product, so only the differences between antennas remain.
One source is assumed: the largest eigenvector spans the signal, the other
N_ANT - 1 the noise subspace E_n, and the estimate is the peak of
P(phi, theta) = 1 / ||E_n^H a(phi, theta)||^2, searched on a 2 degree grid
and refined on a 0.1 degree grid around the peak.
"""
import numpy as np

from src.music.steering import steering_matrix


def covariance(seg):
    """R (N_ANT x N_ANT) from segments of shape (n_ant, n) or (n_acq, n_ant, n)."""
    seg = np.asarray(seg)
    X = seg if seg.ndim == 2 else np.transpose(seg, (1, 0, 2)).reshape(seg.shape[1], -1)
    return (X @ X.conj().T) / X.shape[1]


def noise_subspace(R, n_sources=1):
    """Noise subspace E_n and the eigenvalues in decreasing order."""
    evals, evecs = np.linalg.eigh(R)
    order = np.argsort(evals)[::-1]
    return evecs[:, order][:, n_sources:], evals[order]


def spectrum(R, phi_grid, theta_grid, n_sources=1):
    """Pseudospectrum P on the grid, with the meshgrids and the eigenvalues."""
    E_n, evals = noise_subspace(R, n_sources)
    A, PHI, THETA = steering_matrix(phi_grid, theta_grid)
    denom = np.sum(np.abs(np.einsum("mk,mij->kij", E_n.conj(), A)) ** 2, axis=0)
    return 1.0 / (denom + 1e-12), PHI, THETA, evals


def estimate_aoa(R, coarse_deg=2.0, fine_deg=0.1, half_width_deg=2.0, el_range=(-90.0, 0.0)):
    """Azimuth and elevation [deg] of the pseudospectrum peak, and the eigenvalues."""
    phi = np.deg2rad(np.arange(-180.0, 180.0 + 1e-9, coarse_deg))
    theta = np.deg2rad(np.arange(el_range[0], el_range[1] + 1e-9, coarse_deg))
    P, PHI, THETA, evals = spectrum(R, phi, theta)
    i, j = np.unravel_index(np.argmax(P), P.shape)
    hw, st = np.deg2rad(half_width_deg), np.deg2rad(fine_deg)
    phi_f = np.arange(PHI[i, j] - hw, PHI[i, j] + hw + 1e-12, st)
    theta_f = np.arange(THETA[i, j] - hw, THETA[i, j] + hw + 1e-12, st)
    theta_f = theta_f[(theta_f >= np.deg2rad(el_range[0])) & (theta_f <= np.deg2rad(el_range[1]))]
    P, PHI, THETA, _ = spectrum(R, phi_f, theta_f)
    i, j = np.unravel_index(np.argmax(P), P.shape)
    return float(np.rad2deg(PHI[i, j])), float(np.rad2deg(THETA[i, j])), evals