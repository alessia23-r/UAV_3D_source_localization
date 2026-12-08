"""
Calibration of the chart (network frozen): a small net T: R^odim -> R^width -> R^3 (ReLU, MSE, Adam,
inputs and outputs standardised) trained on `frac` of the train sources with known
position. Repeated over `draws` draws of the known sources (seeds 100, 101, ...).
Width, learning rate, weight decay and iterations are in the config (calib.net); calib_tuning.py chooses them for a model.
"""
import numpy as np
import torch
import torch.nn as nn


# network of the screening; the new runs have theirs in configs/<pipeline>.json (calib.net)
NET = dict(width=64, lr=3e-3, wd=1e-4, iters=3000)


def mini_net(zk, pk, zq, device="cpu", iters=3000, seed=0, width=64, lr=3e-3, wd=1e-4):
    zm, zs = zk.mean(0), zk.std(0) + 1e-6
    pm, ps = pk.mean(0), pk.std(0) + 1e-6
    torch.manual_seed(seed)
    T = nn.Sequential(nn.Linear(zk.shape[1], width), nn.ReLU(), nn.Linear(width, 3)).to(device)
    o = torch.optim.Adam(T.parameters(), lr=lr, weight_decay=wd)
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


def known_sources(train, has_input, frac=0.05, draws=3):
    """The sources with known position of every draw, taken among the train sources that the drone hears."""
    pool = np.asarray(train)[np.asarray(has_input)[train]]
    n_known = int(round(frac * len(train)))
    return [np.random.default_rng(100 + d).choice(pool, n_known, replace=False) for d in range(draws)]


def calibrate(Z, pos, train, has_input, query, frac=0.05, draws=3, device="cpu", net=None):
    """Z (S, odim) chart of every source, net the values that differ from NET.
    Returns predictions (draws, len(query), 3) and the known ids."""
    known = known_sources(train, has_input, frac, draws)
    preds = [mini_net(Z[kn], pos[kn], Z[query], device=device, seed=d, **dict(NET, **(net or {}))) for d, kn in enumerate(known)]
    return np.stack(preds), known
