"""
Triplets (A, B, C) with "B closer to A than C", decided with the true positions of the train sources.
The network sees only the order, never the metres: weak supervision, the upper bound of this family
(genie aided selection, Euchner et al. 2022).

Each batch: a share `local_frac` of local triplets (B among the k true nearest neighbours of A, C a random
train source) and the rest band triplets: around every anchor the other sources fall in distance bands with
edges `rings` [m]; B comes from a band i, C from a farther band j (the next one with probability p_next,
otherwise any farther one).
Only sources with at least one usable waypoint take part (the others have no input).
"""
import numpy as np
import torch


class TrueTriplets:
    def __init__(self, pos, train, has_input, k=20, rings=(5, 10, 20, 40, 80), p_next=0.5, local_frac=0.5,
                 device="cpu", seed=0):
        self.dev = device
        self.ids = torch.from_numpy(np.asarray(train)[np.asarray(has_input)[train]]).to(device)   # global ids
        P = torch.from_numpy(np.asarray(pos, np.float32)[self.ids.cpu().numpy()]).to(device)
        n = len(P)
        D = torch.cdist(P, P)
        D.fill_diagonal_(float("inf"))
        self.knn = torch.topk(D, k, largest=False).indices                  # (n, k) local indices
        D.fill_diagonal_(0.0)
        self.GS, self.ORD = torch.sort(D, dim=1)                              # nearest first, self at 0
        edges = torch.tensor([0.0] + list(rings) + [float("inf")], device=device)
        gs = self.GS.contiguous()
        self.LO = torch.searchsorted(gs, edges[:-1].expand(n, -1).contiguous(), right=True)
        self.HI = torch.searchsorted(gs, edges[1:].expand(n, -1).contiguous(), right=False)
        self.HI[:, -1] = n
        self.nb = len(rings) + 1
        self.k, self.p_next, self.local_frac, self.n = k, p_next, local_frac, n
        self.g = torch.Generator(device=device).manual_seed(seed)

    def _rand(self, *shape):
        return torch.rand(*shape, device=self.dev, generator=self.g)

    def _randint(self, hi, shape):
        return torch.randint(0, hi, shape, device=self.dev, generator=self.g)

    def local(self, m):
        a = self._randint(self.n, (m,))
        b = self.knn[a, self._randint(self.k, (m,))]
        c = self._randint(self.n, (m,))
        return a, b, c

    def bands(self, m):
        """Oversampled 2x, then the valid ones (both bands non empty) up to m."""
        mm = 2 * m
        a = self._randint(self.n, (mm,))
        i = self._randint(self.nb - 1, (mm,))
        jr = i + 1 + (self._rand(mm) * (self.nb - 1 - i).float()).long()
        j = torch.where(self._rand(mm) < self.p_next, i + 1, jr).clamp(max=self.nb - 1)
        lo, hi = self.LO[a], self.HI[a]
        lb, hb = lo.gather(1, i[:, None])[:, 0], hi.gather(1, i[:, None])[:, 0]
        lc, hc = lo.gather(1, j[:, None])[:, 0], hi.gather(1, j[:, None])[:, 0]
        ok = (hb > lb) & (hc > lc)
        rb = (lb + (self._rand(mm) * (hb - lb).clamp(min=1)).long()).clamp(max=self.n - 1)
        rc = (lc + (self._rand(mm) * (hc - lc).clamp(min=1)).long()).clamp(max=self.n - 1)
        k = torch.nonzero(ok)[:, 0][:m]
        return a[k], self.ORD[a[k], rb[k]], self.ORD[a[k], rc[k]]

    def sample(self, m):
        """m triplets as global source ids (A, B, C)."""
        ml = int(round(self.local_frac * m))
        a1, b1, c1 = self.local(ml)
        a2, b2, c2 = self.bands(m - ml)
        a, b, c = torch.cat([a1, a2]), torch.cat([b1, b2]), torch.cat([c1, c2])
        return self.ids[a], self.ids[b], self.ids[c]
