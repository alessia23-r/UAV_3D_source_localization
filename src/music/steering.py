"""
Steering vectors of the drone array for MUSIC (system model, eq. 19). The
element positions come from Sionna's PlanarArray, rotated by RX_ORIENTATION
with Sionna's own rotation, so they match the geometry of the dataset element
by element. A direction (phi, theta) has the azimuth phi measured from +x in
the horizontal plane and the elevation theta from the horizon, negative below
the drone; k is the unit vector from the drone to the source and
a[a] = exp(j 2 pi p_a . k) / sqrt(N), with p_a in wavelengths.
"""
import numpy as np
import mitsuba as mi
import sionna.rt as rt
from sionna.rt.utils.geometry import rotation_matrix

from src.common.config import (ARRAY_ROWS, ARRAY_COLS, ARRAY_SPACING, ARRAY_PATTERN,
                               ARRAY_POLARIZATION, RX_ORIENTATION, N_ANT)


def element_positions():
    """Element positions in wavelengths, scene frame, shape (N_ANT, 3)."""
    arr = rt.PlanarArray(num_rows=ARRAY_ROWS, num_cols=ARRAY_COLS,
                         vertical_spacing=ARRAY_SPACING, horizontal_spacing=ARRAY_SPACING,
                         pattern=ARRAY_PATTERN, polarization=ARRAY_POLARIZATION)
    pos = np.array(arr.normalized_positions, dtype=float)
    if pos.shape[0] == 3:                          # Mitsuba is column major
        pos = pos.T
    R = np.array(rotation_matrix(mi.Point3f(*[float(a) for a in RX_ORIENTATION]))).reshape(3, 3)
    return pos @ R.T


POS_WL = element_positions()


def direction(phi, theta):
    """Unit vector from the drone to the source, shape (..., 3), angles in radians."""
    phi, theta = np.asarray(phi, float), np.asarray(theta, float)
    ct = np.cos(theta)
    return np.stack([ct * np.cos(phi), ct * np.sin(phi), np.sin(theta)], axis=-1)


def steering_vector(phi, theta, pos=POS_WL):
    """a(phi, theta), shape (N_ANT,), unit norm."""
    return np.exp(2j * np.pi * (pos @ direction(phi, theta))) / np.sqrt(N_ANT)


def steering_matrix(phi_grid, theta_grid, pos=POS_WL):
    """Steering vectors on a grid: A (N_ANT, n_phi, n_theta) and the meshgrids PHI, THETA."""
    PHI, THETA = np.meshgrid(phi_grid, theta_grid, indexing="ij")
    A = np.exp(2j * np.pi * np.tensordot(pos, direction(PHI, THETA), axes=([1], [2]))) / np.sqrt(N_ANT)
    return A, PHI, THETA