"""
Supervised reference: the same network as the charting (row encoder and head), taught with the true position of every train
source instead of the triplets. It says how much is lost with the order of the distances and 5% of known positions.

    chart point (32 numbers) -> one linear layer -> x, y, z       no calibration network, the output is already in metres

The loss is the 3D distance from the true position, mean over the batch. The two branches of the feat pipeline have their own
linear layer and the same auxiliary weight as with the triplets (loss.aux). A step sees as many sources as with the triplets
(3 x train.batch), so the same config costs the same.

It is switched on by "method": "supervised" in the config. For the comparison it is tuned as the others, only on the architecture
chosen for all the scenarios (choice.py), with the same space and number of trials:

    python -m src.charting.common.tuning --scenario rural_lawn --supervised           results/supervised/<scenario>/
    python -m src.charting.common.crossval --best --supervised --scenario rural_lawn
    python -m src.charting.common.final --scene rural --supervised
    python -m src.charting.common.train --pipeline feat --scenario plain_circle --name sup --set method=supervised     one run
"""
import numpy as np
import torch
import torch.nn as nn

from src.charting.common.data import ROOT

OUT = ROOT / "results" / "supervised"


def is_supervised(cfg):
    m = cfg.get("method", "triplets")
    if m not in ("triplets", "supervised"):
        raise ValueError(f"method {m}: triplets or supervised")
    return m == "supervised"


class Position(nn.Module):
    """forward(x (b, W, D), mk (b, W)) -> position (b, 3) [m], [position of every branch] (empty with one branch), row summaries."""
    def __init__(self, net, branches, odim, pos):
        super().__init__()
        self.net, self.out = net, nn.Linear(odim, 3)
        self.aux = nn.ModuleList(nn.Linear(odim, 3) for _ in range(branches if branches > 1 else 0))
        self.register_buffer("centre", torch.as_tensor(pos.mean(0), dtype=torch.float32))      # the layers work around 0 and 1;
        self.register_buffer("scale", torch.tensor(float(pos.std(0).max())))                   # one scale: a metre counts the same in x, y, z

    def forward(self, x, mk):
        z, zs, rs = self.net(x, mk)
        return self.centre + self.scale * self.out(z), [self.centre + self.scale * f(b) for f, b in zip(self.aux, zs)], rs


class Sources:
    """Batches of train sources that the drone hears, different inside a batch."""
    def __init__(self, train, has_input, device="cpu", seed=0):
        self.ids = torch.from_numpy(np.asarray(train)[np.asarray(has_input)[train]]).to(device)
        self.n, self.g = len(self.ids), torch.Generator(device=device).manual_seed(seed)

    def sample(self, m):
        return self.ids[torch.randperm(self.n, device=self.ids.device, generator=self.g)[:m]]


def loss(net, p, ps, true, aux):
    """Mean 3D distance, in units of net.scale. Returns the loss and the mean errors in metres."""
    d = [torch.linalg.vector_norm(x - true, dim=1).mean() for x in (p, *ps)]
    return (d[0] + aux * sum(d[1:])) / net.scale, {"error_m": d[0].item(), **{f"aux{k}_m": v.item() for k, v in enumerate(d[1:])}}
