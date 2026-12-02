import numpy as np
import torch

from src.charting.common.triplets import TrueTriplets


def make(n=600, seed=0):
    rng = np.random.default_rng(seed)
    pos = np.c_[rng.uniform(0, 200, (n, 2)), rng.uniform(0, 5, n)]
    has = rng.uniform(size=n) > 0.05
    train = np.sort(rng.choice(n, 400, replace=False))
    return pos, train, has


def test_triplets_order_and_inputs():
    pos, train, has = make()
    t = TrueTriplets(pos, train, has, rings=(5, 10, 20, 40, 80))
    A, B, C = (x.numpy() for x in t.sample(512))
    assert len(A) > 400
    ok = set(train[has[train]].tolist())
    assert all(s in ok for s in np.r_[A, B, C])
    n_local = int(round(0.5 * 512))
    dab = np.linalg.norm(pos[A] - pos[B], axis=1)
    dac = np.linalg.norm(pos[A] - pos[C], axis=1)
    assert (dab[n_local:] < dac[n_local:]).all()           # band triplets: B always in a closer band
    assert np.median(dab[:n_local]) < np.median(dac[:n_local])


def test_local_neighbours_are_true_neighbours():
    pos, train, has = make()
    t = TrueTriplets(pos, train, has, k=5)
    A, B, _ = t.local(200)
    P = pos[t.ids.numpy()]
    D = np.linalg.norm(P[:, None] - P[None], axis=2)
    np.fill_diagonal(D, np.inf)
    kth = np.sort(D, 1)[:, 4]
    assert (D[A.numpy(), B.numpy()] <= kth[A.numpy()] + 1e-6).all()
