"""
From the MUSIC directions of the waypoints to one 3D source position
(system model, section 10.3). Each waypoint gives a line from the drone along
the estimated direction; the estimate is the point closest to all lines in the
least squares sense, (sum_k P_k) p = sum_k P_k q_k with P_k = I - u_k u_k^T.
Waypoints: those with estimated SNR above eta, the MAX_WP strongest of them;
with fewer than MIN_WP the source is not localized.
"""
import numpy as np

from src.music.steering import direction

MAX_WP, MIN_WP = 4, 4


def triangulate(origins, directions):
    """Least squares point closest to the lines (origin q_k, direction u_k) and the condition number."""
    M, b = np.zeros((3, 3)), np.zeros(3)
    for q, u in zip(np.asarray(origins, float), np.asarray(directions, float)):
        u = u / np.linalg.norm(u)
        P = np.eye(3) - np.outer(u, u)
        M += P
        b += P @ q
    ev = np.linalg.eigvalsh(M)
    return np.linalg.solve(M, b), float(ev[-1] / max(ev[0], 1e-12))


def localize(drone_pos, phi_deg, theta_deg, snr_db, eta_db, max_wp=MAX_WP, min_wp=MIN_WP):
    """Position of one source from its waypoints, or (None, None) if too few are audible."""
    snr_db = np.asarray(snr_db, float)
    ok = np.where((snr_db > eta_db) & np.isfinite(np.asarray(phi_deg, float)))[0]
    if ok.size < min_wp:
        return None, None
    sel = ok[np.argsort(-snr_db[ok])[:max_wp]]
    u = direction(np.deg2rad(np.asarray(phi_deg)[sel]), np.deg2rad(np.asarray(theta_deg)[sel]))
    return triangulate(np.asarray(drone_pos)[sel], u)
