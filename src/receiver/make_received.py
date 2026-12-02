"""
Received dataset: every link of a scenario passed through the receiver once, with a
fixed seed, so MUSIC and channel charting read the same acquisitions and the same noise.
For each link: N acquisitions, each one a new transmission (random phase and start time,
also with N = 1; --fixed-tx for the old time zero transmission with N = 1), each searched, tested and cut on its own; the estimated SNR from all
the preamble segments; the spatial covariance as the average of y y^H over all of them;
usable if every acquisition is detected and the SNR is above eta.
Charting features: with N = 1 the LS taps are stored (features computed when loading);
with N > 1 the feature cov+adp_align is stored, with the second order terms of the taps
summed over the N acquisitions (src/charting/features.py).

Run from the repo root: python -m src.receiver.make_received scenario1 --n-acq 1 [--nf 10]
Output: data/received/<scenario>_N<n>_P<p>.npz, with _F<nf> added when the noise figure is not the
default one (so the files at F = 6 dB keep their name).
"""
import argparse
import time
from pathlib import Path

import numpy as np

from src.common.config import P_TX_DBM, NOISE_FIGURE_DB, noise_floor_w, PFA, ZC_LENGTH
from src.dataset.scenarios import eta_db as scenario_eta
from src.receiver.receiver import acquire, process, LAGS
from src.charting import features as FT

ROOT = Path(__file__).resolve().parents[2]
IN_DIR, OUT_DIR = ROOT / "data" / "datasets", ROOT / "data" / "received"
COPY = ("source_idx", "waypoint_idx", "source_pos", "drone_pos", "num_paths", "rx_gain", "toa")


def out_path(scenario, n_acq, p_tx_dbm=P_TX_DBM, nf_db=NOISE_FIGURE_DB):
    tag = "" if nf_db == NOISE_FIGURE_DB else f"_F{nf_db:g}"
    return OUT_DIR / f"{scenario}_N{n_acq}_P{p_tx_dbm:g}{tag}.npz"


def main(scenario, n_acq=1, p_tx_dbm=P_TX_DBM, seed=0, nf_db=NOISE_FIGURE_DB, fixed_tx=False):
    noise_w = noise_floor_w(nf_db)
    eta = scenario_eta(scenario)                       # threshold of this scenario
    d = np.load(IN_DIR / f"{scenario}.npz")
    iq = d["iq"]                                       # loaded once
    n, n_ant = iq.shape[0], iq.shape[1]
    rng = np.random.default_rng(seed)

    snr = np.full(n, -np.inf)
    l_hat = np.zeros((n, n_acq), int)
    t_det = np.zeros((n, n_acq))
    detected = np.zeros(n, bool)
    R = np.zeros((n, n_ant, n_ant), np.complex64)
    h_hat = np.zeros((n, n_ant, LAGS.size), np.complex64) if n_acq == 1 else None
    feat = np.zeros((n, FT.N_FEAT), np.float32) if n_acq > 1 else None

    t0 = time.time()
    for k in range(n):
        out = [process(acquire(iq[k], rng, p_tx_dbm=p_tx_dbm, noise_w=noise_w, random_tx=not fixed_tx), noise_w=noise_w) for _ in range(n_acq)]
        segs = np.stack([o["seg"] for o in out])                       # (n_acq, n_ant, 139)
        p = float(np.mean(np.abs(segs) ** 2))
        snr[k] = 10 * np.log10((p - noise_w) / noise_w) if p > noise_w else -np.inf
        l_hat[k] = [o["l_hat"] for o in out]
        t_det[k] = [o["t_det"] for o in out]
        detected[k] = all(o["detected"] for o in out)
        X = np.transpose(segs, (1, 0, 2)).reshape(n_ant, -1)
        R[k] = (X @ X.conj().T) / X.shape[1]
        if h_hat is not None:
            h_hat[k] = out[0]["h_hat"]
        else:
            Rf, Pf = FT.second_order(np.stack([o["h_hat"] for o in out]))   # each acquisition on its own peak
            feat[k] = FT.normalize(Rf.sum(0, keepdims=True), Pf.sum(0, keepdims=True))[0]
        if (k + 1) % 10000 == 0:
            print(f"  {k + 1}/{n} links, {(time.time() - t0) / 60:.1f} min")

    usable = detected & (snr > eta)
    data = {c: d[c] for c in COPY}
    data.update(snr_db=snr, l_hat=l_hat, t_det=t_det, detected=detected, usable=usable, R=R,
                heights_agl=d["heights_agl"], scenario=scenario, n_acq=n_acq, p_tx_dbm=p_tx_dbm,
                seed=seed, nf_db=nf_db, random_tx=not fixed_tx, noise_w=noise_w, eta_db=eta, pfa=PFA, n_vectors=n_acq * ZC_LENGTH)
    if h_hat is not None:
        data["h_hat"] = h_hat
    if feat is not None:
        data["feat"] = feat
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(out_path(scenario, n_acq, p_tx_dbm, nf_db), **data)
    print(f"{scenario}, N = {n_acq}, P_tx {p_tx_dbm:g} dBm, F {nf_db:g} dB, eta {eta:g} dB: usable {100 * usable.mean():.1f}% "
          f"(detected {100 * detected.mean():.1f}%) -> {out_path(scenario, n_acq, p_tx_dbm, nf_db)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("scenario")
    ap.add_argument("--n-acq", type=int, default=1)
    ap.add_argument("--p-tx", type=float, default=P_TX_DBM)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--nf", type=float, default=NOISE_FIGURE_DB, help="receiver noise figure [dB]")
    ap.add_argument("--fixed-tx", action="store_true", help="old behaviour: with N = 1 transmission at time 0")
    a = ap.parse_args()
    main(a.scenario, a.n_acq, a.p_tx, a.seed, a.nf, a.fixed_tx)