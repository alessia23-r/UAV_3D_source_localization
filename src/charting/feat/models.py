"""
Networks of the feat pipeline: two branches, covariance and ADP, each with its row encoder and its head
across the waypoints (src/charting/common/blocks.py); the two branch charts are fused into z in R^odim and
also returned, for the auxiliary loss terms (loss.aux). The network never sees the drone or source positions.

Row encoders (model.row), the same weights on every row, rows of non usable waypoints zeroed after it:
    mlp     Linear -> ReLU -> LayerNorm -> Linear -> ReLU, on each feature
    linear  one Linear on each feature (token projection of a pure Transformer: row linear + head tf)
    cnn     covariance as a 2 x 16 x 16 image (real, imaginary; Hermitian rebuilt), 2D convolutions;
            ADP as 16 beams x 124 taps, circular 1D convolutions along the delay
    array   covariance as in cnn; ADP as the 4 x 4 grid of DFT beams (B = F4 x F4) x 124 taps, 3D convolutions
Architectures of the experiments (the same 7 as the csi pipeline): mlp_mlp, cnn_cnn, linear_tf (Transformer),
cnn_mlp, cnn_tf, cnn_gru, array_mlp; every one in size S, M, L.
"""
import numpy as np
import torch
import torch.nn as nn

from src.charting.common.blocks import SIZES, HEADS, LinkHead, ArrayRows, Conv1dRows, mlp_rows, per_row

N_ANT, N_COV = 16, 256
IU16 = np.triu_indices(N_ANT, 1)


class CovRows(nn.Module):
    """Covariance feature (256: diag, sqrt2 Re and Im of the upper triangle) -> 2 x 16 x 16 image -> ro."""
    def __init__(self, sz):
        super().__init__()
        nf = sz["nf"]
        self.c = nn.Sequential(nn.Conv2d(2, nf, 3, padding=1), nn.ReLU(),
                               nn.Conv2d(nf, nf, 3, stride=2, padding=1), nn.ReLU(),
                               nn.Conv2d(nf, nf, 3, stride=2, padding=1), nn.ReLU())
        self.o = nn.Sequential(nn.Flatten(), nn.Linear(nf * 16, sz["ro"]), nn.ReLU())
        self.register_buffer("iu0", torch.tensor(IU16[0]))
        self.register_buffer("iu1", torch.tensor(IU16[1]))

    def forward(self, v):
        n = len(v)
        re = v.new_zeros((n, N_ANT, N_ANT))
        im = v.new_zeros((n, N_ANT, N_ANT))
        ar = torch.arange(N_ANT, device=v.device)
        re[:, ar, ar] = v[:, :16]
        re[:, self.iu0, self.iu1] = v[:, 16:136]
        re[:, self.iu1, self.iu0] = v[:, 16:136]
        im[:, self.iu0, self.iu1] = v[:, 136:256]
        im[:, self.iu1, self.iu0] = -v[:, 136:256]
        return self.o(self.c(torch.stack([re, im], 1)))


class Net(nn.Module):
    """forward(x (b, W, D), mk (b, W)) -> z (b, odim), [z_cov, z_adp], [row summaries cov, adp]."""
    def __init__(self, D, W, row="cnn", head="mlp", size="M", odim=32, link_head=False):
        super().__init__()
        sz = SIZES[size]
        n_adp = D - N_COV
        if row == "cnn":
            self.rows_cov, self.rows_adp = CovRows(sz), Conv1dRows(N_ANT, n_adp // N_ANT, sz)
        elif row == "array":
            self.rows_cov, self.rows_adp = CovRows(sz), ArrayRows(1, n_adp // N_ANT, sz)
        elif row == "mlp":
            self.rows_cov, self.rows_adp = mlp_rows(N_COV, sz), mlp_rows(n_adp, sz)
        elif row == "linear":
            self.rows_cov, self.rows_adp = nn.Linear(N_COV, sz["ro"]), nn.Linear(n_adp, sz["ro"])
        elif row == "none":                                             # no row encoder: the raw rows go to the heads
            self.rows_cov, self.rows_adp = nn.Identity(), nn.Identity()
        else:
            raise ValueError(row)
        if row == "none":                                               # flat: heads on all W x D numbers, small hidden
            self.head_cov = HEADS[head](W, dict(sz, ro=N_COV, hh=128), odim)
            self.head_adp = HEADS[head](W, dict(sz, ro=n_adp, hh=128), odim)
        else:
            self.head_cov, self.head_adp = HEADS[head](W, sz, odim), HEADS[head](W, sz, odim)
        self.fusion = nn.Sequential(nn.Linear(2 * odim, 64), nn.ReLU(), nn.Linear(64, odim))
        self.link = LinkHead(W, 2 * sz["ro"], odim) if link_head else None

    def forward(self, x, mk):
        rc = per_row(self.rows_cov, x[..., :N_COV]) * mk[..., None]
        ra = per_row(self.rows_adp, x[..., N_COV:]) * mk[..., None]
        zc, za = self.head_cov(rc, mk), self.head_adp(ra, mk)
        return self.fusion(torch.cat([zc, za], 1)), [zc, za], [rc, ra]
