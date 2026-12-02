"""
Merge of duplicate specular paths returned by the Sionna RT PathSolver.

On terrain built from a DGM, neighbouring triangles are almost coplanar. In the
validation phase of the image method (image_method.py, _backtrack) a candidate
whose ray hits a neighbouring triangle is still accepted if the two images are
closer than 1 cm, and it is relabelled with the triangle that was hit. There is
no second deduplication, so the same physical reflection is returned several
times, each copy with full amplitude.

Two paths of the same link are the SAME physical path if
  1. they have the same sequence of interactions and all of them are specular;
  2. at every bounce, the two bounce points fall inside the first Fresnel zone
     of that bounce (long half axis r1 / sin(psi), measured on the surface);
  3. optional, OFF by default (check_arrival=True to enable): they reach the
     receiver from the same direction (within ANG_MAX degrees). In scene v3 it
     never rejects a pair (copies differ by < 0.05 deg, real doubles by
     0.2-0.6 deg): conditions 2 and 4 already separate them. The departure
     direction is never checked by default (check_departure): 1-2 m from the
     source, copies a few cm apart already leave more than 1 degree apart;
  4. their lengths differ by less than lambda / 4 (they add in phase).
Of every group only the strongest path is kept. LOS, diffuse, refracted and
diffracted paths are never merged.
"""

import numpy as np

C0 = 299792458.0
try:                                  # codes from Sionna if installed, otherwise the 2.1.0 values
    from sionna.rt import InteractionType as _IT
    SPECULAR, NONE = int(_IT.SPECULAR), int(_IT.NONE)
except ImportError:
    SPECULAR, NONE = 1, 0
ANG_MAX = 1.0         # deg, max difference in departure / arrival direction
SIN_PSI_MIN = 1e-3    # lower bound of the grazing angle sine (avoids infinite zones)


def _unit(v):
    return v / np.linalg.norm(v)


def _bounce_geometry(points):
    """For the polyline tx, P1..Pn, rx: for every bounce the long half axis of the
    first Fresnel zone needs d1, d2 (lengths along the path before / after the bounce),
    the surface normal and the grazing angle. The normal is not read from the mesh:
    for a specular bounce it is the direction of (outgoing - incoming)."""
    seg = np.linalg.norm(np.diff(points, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    total = cum[-1]
    out = []
    for k in range(1, len(points) - 1):
        u_in = _unit(points[k] - points[k - 1])
        u_out = _unit(points[k + 1] - points[k])
        n = _unit(u_out - u_in)
        sin_psi = max(abs(u_in @ n), SIN_PSI_MIN)
        out.append(dict(d1=cum[k], d2=total - cum[k], n=n, sin_psi=sin_psi))
    return out


def same_path(pts_i, pts_j, len_i, len_j, lam, geo_i=None, ang_max=ANG_MAX, check_departure=False,
              check_arrival=False):
    """True if the two specular paths (polylines tx, P1..Pn, rx with the same n)
    are the same physical path."""
    if abs(len_i - len_j) >= lam / 4:                                  # phase
        return False
    ends = ([(-2, -1)] if check_arrival else []) + ([(1, 0)] if check_departure else [])
    for a, b in ends:
        u_i, u_j = _unit(pts_i[a] - pts_i[b]), _unit(pts_j[a] - pts_j[b])
        if np.degrees(np.arccos(np.clip(u_i @ u_j, -1, 1))) >= ang_max:
            return False
    geo_i = geo_i if geo_i is not None else _bounce_geometry(pts_i)
    for k, g in enumerate(geo_i, start=1):                             # Fresnel zone, bounce by bounce
        r1 = np.sqrt(lam * g['d1'] * g['d2'] / (g['d1'] + g['d2']))
        delta = pts_j[k] - pts_i[k]
        along_surface = np.linalg.norm(delta - (delta @ g['n']) * g['n'])
        if along_surface >= r1 / g['sin_psi']:
            return False
    return True


def merge_link(types, vertices, power, length, valid, tx, rx, lam, ang_max=ANG_MAX, check_departure=False,
               check_arrival=False):
    """Merge the duplicate paths of ONE link.

    types    (D, P)     interaction types per depth (0 = none)
    vertices (D, P, 3)  interaction points
    power    (P,)       path power (any linear unit)
    length   (P,)       path length [m] (= tau * c)
    valid    (P,)       Sionna validity mask
    tx, rx   (3,)       source and receiver positions
    Returns the keep mask (P,): valid paths minus the dropped copies.
    """
    types, vertices = np.asarray(types), np.asarray(vertices, float)
    power, length = np.asarray(power, float), np.asarray(length, float)
    keep = np.asarray(valid, bool).copy()
    n_int = (types != NONE).sum(0)
    pure_spec = np.array([n_int[p] > 0 and np.all(types[:n_int[p], p] == SPECULAR)
                          for p in range(types.shape[1])], dtype=bool)  # dtype: a link with no path gives an empty list
    cand = np.where(keep & pure_spec)[0]

    # paths are compared only inside groups with the same number of bounces
    for n in np.unique(n_int[cand]):
        idx = cand[n_int[cand] == n]
        if len(idx) < 2:
            continue
        pts = {p: np.vstack([tx, vertices[:n, p], rx]) for p in idx}
        geo = {p: _bounce_geometry(pts[p]) for p in idx}
        parent = {p: p for p in idx}

        def find(p):
            while parent[p] != p:
                parent[p] = parent[parent[p]]
                p = parent[p]
            return p

        for a in range(len(idx)):
            for b in range(a + 1, len(idx)):
                i, j = idx[a], idx[b]
                if find(i) != find(j) and same_path(pts[i], pts[j], length[i], length[j], lam, geo[i], ang_max,
                                                       check_departure, check_arrival):
                    parent[find(j)] = find(i)

        groups = {}
        for p in idx:
            groups.setdefault(find(p), []).append(p)
        for g in groups.values():
            best = max(g, key=lambda p: power[p])
            for p in g:
                if p != best:
                    keep[p] = False
    return keep


def merge_paths(paths, tx_pos, rx_pos, lam, ang_max=ANG_MAX, check_departure=False, check_arrival=False):
    """Keep mask for a whole sionna.rt.Paths object (synthetic arrays).

    tx_pos (num_tx, 3), rx_pos (num_rx, 3): positions in the order of
    scene.transmitters / scene.receivers.
    Returns a boolean array (num_rx, num_tx, num_paths): True = keep the path.
    Use it to set the amplitude of the dropped paths to zero before computing
    CIR / CFR.
    """
    a, tau = paths.cir(normalize_delays=False, out_type='numpy')
    a = np.asarray(a[0]) + 1j * np.asarray(a[1]) if isinstance(a, tuple) else np.asarray(a)
    power = np.mean(np.abs(a) ** 2, axis=(1, 3, 5))                     # (rx, tx, path)
    length = np.asarray(tau) * C0
    valid = np.asarray(paths.valid.numpy()).astype(bool)
    types = np.asarray(paths.interactions.numpy())                      # (D, rx, tx, path)
    verts = np.asarray(paths.vertices.numpy())                          # (D, rx, tx, path, 3)

    keep = np.zeros_like(valid)
    for r in range(valid.shape[0]):
        for t in range(valid.shape[1]):
            keep[r, t] = merge_link(types[:, r, t], verts[:, r, t], power[r, t], length[r, t],
                                    valid[r, t], np.asarray(tx_pos[t], float),
                                    np.asarray(rx_pos[r], float), lam, ang_max, check_departure,
                                    check_arrival)
    return keep


def _cir_numpy(paths, normalize_delays=True):
    a, tau = paths.cir(normalize_delays=normalize_delays, out_type='numpy')
    a = np.asarray(a[0]) + 1j * np.asarray(a[1]) if isinstance(a, tuple) else np.asarray(a)
    return a, np.asarray(tau)


def merged_cir(paths, tx_pos, rx_pos, lam, normalize_delays=True, ang_max=ANG_MAX, check_arrival=False):
    """CIR of ONE link (1 tx, 1 rx) with the duplicate copies removed.

    Returns (a, tau, interactions, n_dropped) with the same layout as
    paths.cir(out_type='numpy') and paths.interactions.numpy(), only the
    dropped copies are taken out of the path axis. Invalid slots are left
    untouched, so the path count keeps its old meaning.
    """
    keep = merge_paths(paths, [tx_pos], [rx_pos], lam, ang_max, check_arrival=check_arrival)[0, 0]
    valid = np.asarray(paths.valid.numpy()).astype(bool)[0, 0]
    slots = ~(valid & ~keep)                                                 # drop only the copies
    a, tau = _cir_numpy(paths, normalize_delays)
    inter = np.asarray(paths.interactions.numpy())
    return a[..., slots, :], tau[..., slots], inter[..., slots], int((~slots).sum())


def taps_from_cir(a, tau, l_min, l_max, bandwidth):
    """Discrete-time channel of one link, same formula as paths.taps():
    h[ant, l] = sum_i a_i sinc(l - W tau_i), l = l_min .. l_max.
    a: cir layout (1, n_ant, 1, 1, P, 1), tau: (1, 1, P). Returns (n_ant, L)."""
    a = np.asarray(a)[0, :, 0, 0, :, 0]
    t = np.asarray(tau)[0, 0, :]
    ok = t >= 0                                                              # invalid slots have tau = -1
    lags = np.arange(l_min, l_max + 1)
    S = np.sinc(lags[None, :] - bandwidth * t[ok, None])                     # (P, L)
    return a[:, ok] @ S


# ---------------------------------------------------------------------------
# Self test on synthetic geometry (no Sionna needed): python merge_paths.py
# ---------------------------------------------------------------------------
if __name__ == '__main__':
    lam = C0 / 28e9
    tx, rx = np.array([0.0, 0.0, 1.5]), np.array([30.0, 0.0, 10.0])

    def ground_point(x):
        return np.array([x, 0.0, 0.0])

    x_spec = 30 * 1.5 / (1.5 + 10.0)                                    # specular point on flat ground
    P = ground_point(x_spec)
    L = np.linalg.norm(P - tx) + np.linalg.norm(rx - P)

    # wall at y = 5 for a ground -> wall path (image method for the wall bounce)
    rx_img = rx * [1, -1, 1] + [0, 10, 0]                               # receiver mirrored on the wall
    t = 1.5 / (1.5 + rx_img[2]); G = tx + t * (rx_img - tx); G[2] = 0.0
    W = G + (rx_img - G) * ((5 - G[1]) / (rx_img[1] - G[1]))
    L2 = np.linalg.norm(G - tx) + np.linalg.norm(W - G) + np.linalg.norm(rx - W)

    paths = [  # (types, points, power, length)
        ([SPECULAR], [P], 1.0, L),                                      # 0 true ground reflection
        ([SPECULAR], [P + [0.010, 0.004, 0]], 0.9, L + 1e-6),           # 1 copy, 1 cm away  -> merge with 0
        ([SPECULAR], [P + [-0.012, 0, 0]], 0.95, L + 2e-6),             # 2 copy             -> merge with 0
        ([SPECULAR], [ground_point(x_spec + 6.0)], 0.5, L + 0.05),      # 3 distinct (other slope) -> keep
        ([SPECULAR, SPECULAR], [G, W], 0.3, L2),                        # 4 ground -> wall
        ([SPECULAR, SPECULAR], [G + [0.01, 0, 0], W + [0, 0, 0.01]], 0.2, L2 + 1e-6),  # 5 copy of 4
        ([2], [P + [0.5, 0, 0]], 0.1, L + 0.01),                        # 6 diffuse -> never merged
    ]
    D, Np = 2, len(paths)
    types = np.zeros((D, Np), int); verts = np.zeros((D, Np, 3))
    for p, (ty, pts, _, _) in enumerate(paths):
        types[:len(ty), p] = ty; verts[:len(pts), p] = pts
    keep = merge_link(types, verts, [x[2] for x in paths], [x[3] for x in paths],
                      np.ones(Np, bool), tx, rx, lam)
    expected = np.array([True, False, False, True, True, False, True])
    print('keep    :', keep.astype(int))
    print('expected:', expected.astype(int))
    print('self test', 'PASSED' if np.array_equal(keep, expected) else 'FAILED')
