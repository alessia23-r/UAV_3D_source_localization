"""
Calibration of the chart (network frozen): a small net T: R^odim -> R^64 -> R^3 (ReLU, MSE, Adam 3e-3,
3000 iterations, inputs and outputs standardised) trained on `frac` of the train sources with known
position. Repeated over `draws` draws of the known sources (seeds 100, 101, ...).
"""
import numpy as np
import torch
import torch.nn as nn


def mini_net(zk, pk, zq, device="cpu", iters=3000, seed=0):
    zm, zs = zk.mean(0), zk.std(0) + 1e-6
    pm, ps = pk.mean(0), pk.std(0) + 1e-6
    torch.manual_seed(seed)
    T = nn.Sequential(nn.Linear(zk.shape[1], 64), nn.ReLU(), nn.Linear(64, 3)).to(device)
    o = torch.optim.Adam(T.parameters(), lr=3e-3, weight_decay=1e-4)
    a = torch.from_numpy((zk - zm) / zs).float().to(device)
    b = torch.from_numpy((pk - pm) / ps).float().to(device)
    for _ in range(iters):
        l = (T(a) - b).pow(2).mean()
        o.zero_grad()
        l.backward()
        o.step()
    with torch.no_grad():
        q = T(torch.from_numpy((zq - zm) / zs).float().to(device)).cpu().numpy()
    return q * ps + pm


def calibrate(Z, pos, train, has_input, query, frac=0.05, draws=3, device="cpu"):
    """Z (S, odim) chart of every source. Returns predictions (draws, len(query), 3) and the known ids."""
    pool = np.asarray(train)[np.asarray(has_input)[train]]
    n_known = int(round(frac * len(train)))
    preds, known = [], []
    for d in range(draws):
        kn = np.random.default_rng(100 + d).choice(pool, n_known, replace=False)
        preds.append(mini_net(Z[kn], pos[kn], Z[query], device=device, seed=d))
        known.append(kn)
    return np.stack(preds), known
