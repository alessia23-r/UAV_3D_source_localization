"""
MUSIC4 baseline on the test sources of a scenario (system model, section 10): per usable waypoint the
direction of arrival from the covariance R of the receiver, then the least squares point closest to the
lines of the MAX_WP = 4 strongest waypoints (src/music/triangulate.py). Same received file, same usable
rule and same split (src/common/split.py) as channel charting.

Run from the repo root:
    python -m src.music.run rural_circle [--workers 16] [--nf 6] [--set test|val] [--n 50] [--waypoints half_right] [--el-up] [--p-tx 10]
With --waypoints (src/common/waypoints.py) only those waypoints are used; if the run with every waypoint is already
there its angles are reused and only the positions are computed again (seconds). With --el-up the elevation is searched
also above the drone (-90 to +90 degrees instead of -90 to 0): with the planar array a direction and its mirror image
in the array plane give the same steering vector, so the sign of the elevation is not observable and the peak may fall
on either image; output with the suffix _elup (flights below some sources). With --p-tx the received file of that
transmit power (make_received.py --p-tx), output with the suffix _P<p>.
Output: results/music/<scenario>[_F<nf>][_P<p>][_elup]_<set>[_<waypoints>].npz with
    ids (source indices), true (N, 3), est (N, 3, NaN if not localized), phi / theta (N, W) [deg]
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"                                  # one thread per worker
import argparse
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from src.common.config import NOISE_FIGURE_DB, P_TX_DBM
from src.common.split import split_sources
from src.music.music import estimate_aoa
from src.music.triangulate import localize
from src.common.waypoints import check, select
from src.receiver.make_received import open_received
from src.metrics.metrics import STATS, loc_stats


def fmt(e):
    """The five error statistics of e, as one line (NaN, not localized, left out)."""
    s = loc_stats(e)
    return "  ".join(f"{k} {s[k]:.2f}" for k in STATS) + " m"

ROOT = Path(__file__).resolve().parents[2]
G = {}


def init(scenario, nf, which="all", el_up=False, p_tx=P_TX_DBM):
    z = open_received(scenario, p_tx_dbm=p_tx, nf_db=nf)
    sidx, widx = z["source_idx"].astype(int), z["waypoint_idx"].astype(int)
    S, W = sidx.max() + 1, widx.max() + 1
    row = -np.ones((S, W), int)
    row[sidx, widx] = np.arange(len(sidx))
    pos = np.zeros((S, 3))
    pos[sidx] = z["source_pos"]
    q = np.zeros((W, 3))
    q[widx] = z["drone_pos"]
    on = np.zeros(W, bool)
    on[select(q, which, scenario)] = True                          # waypoints switched on
    G.update(R=z["R"], snr=z["snr_db"], usable=z["usable"], eta=float(z["eta_db"]), row=row, pos=pos, q=q, W=W, on=on,
             el_range=(-90.0, 90.0) if el_up else (-90.0, 0.0))


def snr_row(s):
    """SNR of the usable and switched on waypoints of source s, -inf elsewhere."""
    rows = G["row"][s]
    ok = (rows >= 0)
    use = np.zeros(G["W"], bool)
    use[ok] = G["usable"][rows[ok]]
    use &= G["on"]
    sn = np.full(G["W"], -np.inf)
    sn[use] = G["snr"][rows[use]]
    return use, sn


def one(s):
    rows = G["row"][s]
    use, sn = snr_row(s)
    phi, th = np.full(G["W"], np.nan), np.full(G["W"], np.nan)
    for w in np.flatnonzero(use):
        phi[w], th[w], _ = estimate_aoa(G["R"][rows[w]].astype(complex), el_range=G["el_range"])
    p, _ = localize(G["q"], phi, th, sn, G["eta"])
    return s, phi, th, (np.full(3, np.nan) if p is None else np.asarray(p, float))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scenario")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--nf", type=float, default=NOISE_FIGURE_DB)
    ap.add_argument("--set", default="test", choices=["test", "val"])
    ap.add_argument("--n", type=int, default=None, help="only the first n sources (quick test)")
    ap.add_argument("--waypoints", default="all", type=check)
    ap.add_argument("--el-up", action="store_true", help="search the elevation also above the drone")
    ap.add_argument("--p-tx", type=float, default=P_TX_DBM, help="transmit power of the received file (make_received.py --p-tx)")
    a = ap.parse_args()

    init(a.scenario, a.nf, a.waypoints, a.el_up, a.p_tx)
    out = ROOT / "results" / "music"
    tag = (("" if a.nf == NOISE_FIGURE_DB else f"_F{a.nf:g}") + ("" if a.p_tx == P_TX_DBM else f"_P{a.p_tx:g}")
           + ("_elup" if a.el_up else ""))
    base = out / f"{a.scenario}{tag}_{a.set}{'_n' + str(a.n) if a.n else ''}.npz"
    f = base.with_name(base.stem + ("" if a.waypoints == "all" else f"_{a.waypoints}") + ".npz")
    if a.waypoints != "all" and base.exists():           # angles of the run with every waypoint, positions again
        z = np.load(base)
        ids, phi, th = z["ids"], z["phi"].copy(), z["theta"].copy()
        phi[:, ~G["on"]], th[:, ~G["on"]] = np.nan, np.nan
        est = np.full((len(ids), 3), np.nan)
        for i, s in enumerate(ids):
            p, _ = localize(G["q"], phi[i], th[i], snr_row(s)[1], G["eta"])
            if p is not None:
                est[i] = p
        e = np.linalg.norm(est - G["pos"][ids], axis=1)
        np.savez(f, ids=ids, true=G["pos"][ids], est=est, phi=phi, theta=th, eta_db=G["eta"])
        print(f"{a.waypoints}: {G['on'].sum()} of {G['W']} waypoints, angles from {base.name}; localized "
              f"{np.isfinite(e).mean():.3f}, 3D {fmt(e)} -> {f}", flush=True)
        return
    ids = split_sources(len(G["pos"]))[a.set]
    if a.n:
        ids = ids[:a.n]
    n, W = len(ids), G["W"]
    est, phi, th = np.full((n, 3), np.nan), np.full((n, W), np.nan), np.full((n, W), np.nan)
    loc = {s: i for i, s in enumerate(ids)}
    t0 = time.time()
    with Pool(a.workers, initializer=init, initargs=(a.scenario, a.nf, a.waypoints, a.el_up, a.p_tx)) as pool:
        for k, (s, ph, t, p) in enumerate(pool.imap_unordered(one, ids, chunksize=8), 1):
            i = loc[s]
            phi[i], th[i], est[i] = ph, t, p
            if k % 500 == 0 or k == n:
                e = np.linalg.norm(est - G["pos"][ids], axis=1)
                print(f"  {k}/{n} sources, {(time.time() - t0) / 60:.1f} min, localized {np.isfinite(e).mean():.3f}, "
                      f"median 3D so far {np.nanmedian(e):.2f} m", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    np.savez(f, ids=ids, true=G["pos"][ids], est=est, phi=phi, theta=th, eta_db=G["eta"])
    print(f"  3D {fmt(np.linalg.norm(est - G['pos'][ids], axis=1))}", flush=True)
    print(f"saved -> {f} ({(time.time() - t0) / 60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
