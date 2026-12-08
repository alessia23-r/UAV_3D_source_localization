"""
Received dataset: every link of a scenario passed through the receiver once, with a
fixed seed, so MUSIC and channel charting read the same acquisitions and the same noise.
For each link: N acquisitions (with N > 1 each one is a new transmission, random phase
and start time; with N = 1 the source transmits at time zero and the whole signal is in the window), each searched, tested and cut on its own; the estimated SNR from all
the preamble segments; the spatial covariance as the average of y y^H over all of them;
usable if every acquisition is detected and the SNR is above eta.
Charting features: with N = 1 the LS taps are stored (features computed when loading);
with N > 1 the feature cov+adp_align is stored, with the second order terms of the taps
summed over the N acquisitions (src/charting/feat/features.py).

Run from the repo root: python -m src.receiver.make_received plain_circle --n-acq 1 [--nf 10]
Output: data/received/<scenario>_N<n>_P<p>.npz, with _F<nf> added when the noise figure is not the
default one (so the files at F = 6 dB keep their name).

When the ray tracing was done in parts (src/dataset/generate.py --collect) the IQ is read from its shards, by several
processes (--workers, all on one machine), and the two large arrays are written apart: <output>_h_hat.npy and
<output>_R.npy. The noise of a link then comes from its own generator (seed, source, waypoint), so it does not depend on
the number of processes. open_received reads both kinds of output.
"""
import argparse
import multiprocessing as mp
import os
import time
from functools import partial
from pathlib import Path

import numpy as np

from src.common.config import N_ANT, P_TX_DBM, NOISE_FIGURE_DB, noise_floor_w, PFA, ZC_LENGTH
from src.dataset.scenarios import eta_db as scenario_eta
from src.receiver.receiver import acquire, process, LAGS
from src.charting.feat import features as FT

ROOT = Path(__file__).resolve().parents[2]
IN_DIR, OUT_DIR = ROOT / "data" / "datasets", ROOT / "data" / "received"
COPY = ("source_idx", "waypoint_idx", "source_pos", "drone_pos", "num_paths", "rx_gain", "toa")


def out_path(scenario, n_acq, p_tx_dbm=P_TX_DBM, nf_db=NOISE_FIGURE_DB):
    tag = "" if nf_db == NOISE_FIGURE_DB else f"_F{nf_db:g}"
    return OUT_DIR / f"{scenario}_N{n_acq}_P{p_tx_dbm:g}{tag}.npz"


LARGE = ("h_hat", "R")


def large_path(f, key):
    return f.with_name(f"{f.stem}_{key}.npy")


class Received:
    """The received file as a dictionary; the large arrays written apart are memory mapped."""
    def __init__(self, f):
        self.f, self.z = f, np.load(f)

    def __getitem__(self, k):
        return np.load(large_path(self.f, k), mmap_mode="r") if k in LARGE and k not in self.z.files else self.z[k]


def open_received(scenario, n_acq=1, p_tx_dbm=P_TX_DBM, nf_db=NOISE_FIGURE_DB):
    return Received(out_path(scenario, n_acq, p_tx_dbm, nf_db))


JOB = {}


def start(**job):
    """What every process needs, sent once and not with every shard."""
    JOB.update(job)


def one_shard(shard):
    """The links of a shard through the receiver: the large arrays go to their files, the rest is returned."""
    links, W, f, seed, p_tx_dbm, noise_w = (JOB[k] for k in ("links", "W", "f", "seed", "p_tx_dbm", "noise_w"))
    with np.load(shard) as z:
        iq, s, w = z["iq"], z["source_idx"].astype(np.int64), z["waypoint_idx"].astype(np.int64)
    rows = np.searchsorted(links, s * W + w)
    h, R = (np.load(large_path(f, k).with_suffix(".tmp.npy"), mmap_mode="r+") for k in LARGE)
    n = len(s)
    snr, l_hat, t_det, detected = np.zeros(n), np.zeros((n, 1), int), np.zeros((n, 1)), np.zeros(n, bool)
    for k in range(n):
        rng = np.random.default_rng([seed, int(s[k]), int(w[k])])
        o = process(acquire(iq[k], rng, p_tx_dbm=p_tx_dbm, noise_w=noise_w), noise_w=noise_w)
        snr[k], l_hat[k], t_det[k], detected[k] = o["snr_db"], o["l_hat"], o["t_det"], o["detected"]
        h[rows[k]] = o["h_hat"]
        R[rows[k]] = (o["seg"] @ o["seg"].conj().T) / o["seg"].shape[1]
    h.flush()
    R.flush()
    return rows, snr, l_hat, t_det, detected


def from_shards(scenario, d, p_tx_dbm, seed, nf_db, workers):
    """The received file of a scenario traced in parts, N = 1."""
    noise_w, eta, f = noise_floor_w(nf_db), scenario_eta(scenario), out_path(scenario, 1, p_tx_dbm, nf_db)
    f.parent.mkdir(parents=True, exist_ok=True)
    s, w = d["source_idx"].astype(np.int64), d["waypoint_idx"].astype(np.int64)
    n, W = len(s), int(w.max()) + 1
    links = s * W + w
    assert (np.diff(links) > 0).all(), "links not in order: run generate --collect again"
    shards = sorted((IN_DIR / f"{scenario}_shards").rglob("shard_*.npz"))
    tmp = {k: large_path(f, k).with_suffix(".tmp.npy") for k in LARGE}
    for k, shape in zip(LARGE, ((n, N_ANT, LAGS.size), (n, N_ANT, N_ANT))):
        np.lib.format.open_memmap(tmp[k], "w+", np.complex64, shape).flush()
    snr, l_hat, t_det = np.full(n, np.nan), np.zeros((n, 1), int), np.zeros((n, 1))
    detected, seen, t0 = np.zeros(n, bool), np.zeros(n, bool), time.time()
    old = {v: os.environ.get(v) for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}
    os.environ.update({v: "1" for v in old})                           # one thread per process, read when it starts
    try:
        job = partial(start, links=links, W=W, f=f, seed=seed, p_tx_dbm=p_tx_dbm, noise_w=noise_w)
        with mp.get_context("spawn").Pool(workers, initializer=job) as pool:
            for i, (rows, *out) in enumerate(pool.imap_unordered(one_shard, shards), 1):
                for a, b in zip((snr, l_hat, t_det, detected), out):
                    a[rows] = b
                seen[rows] = True
                if i % 100 == 0 or i == len(shards):
                    print(f"  {i}/{len(shards)} shards, {(time.time() - t0) / 60:.1f} min", flush=True)
    finally:
        for v, x in old.items():
            os.environ.pop(v) if x is None else os.environ.update({v: x})
    assert seen.all(), f"{(~seen).sum()} links without IQ in the shards"
    usable = detected & (snr > eta)
    for k in LARGE:
        tmp[k].replace(large_path(f, k))
    np.savez(f, **{c: d[c] for c in COPY}, snr_db=snr, l_hat=l_hat, t_det=t_det, detected=detected, usable=usable,
             heights_agl=d["heights_agl"], scenario=scenario, n_acq=1, p_tx_dbm=p_tx_dbm, seed=seed, nf_db=nf_db,
             noise_w=noise_w, eta_db=eta, pfa=PFA, n_vectors=ZC_LENGTH)
    print(f"{scenario}, P_tx {p_tx_dbm:g} dBm, F {nf_db:g} dB, eta {eta:g} dB: usable {100 * usable.mean():.1f}% "
          f"(detected {100 * detected.mean():.1f}%) -> {f}")


def main(scenario, n_acq=1, p_tx_dbm=P_TX_DBM, seed=0, nf_db=NOISE_FIGURE_DB, workers=8):
    noise_w = noise_floor_w(nf_db)
    eta = scenario_eta(scenario)                       # threshold of this scenario
    d = np.load(IN_DIR / f"{scenario}.npz")
    if "iq" not in d.files:
        assert n_acq == 1, "from the shards only with one acquisition"
        return from_shards(scenario, d, p_tx_dbm, seed, nf_db, workers)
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
        out = [process(acquire(iq[k], rng, p_tx_dbm=p_tx_dbm, noise_w=noise_w, random_tx=n_acq > 1), noise_w=noise_w) for _ in range(n_acq)]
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
                seed=seed, nf_db=nf_db, noise_w=noise_w, eta_db=eta, pfa=PFA, n_vectors=n_acq * ZC_LENGTH)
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
    ap.add_argument("--workers", type=int, default=8, help="processes, only for a scenario traced in parts")
    a = ap.parse_args()
    main(a.scenario, a.n_acq, a.p_tx, a.seed, a.nf, a.workers)
