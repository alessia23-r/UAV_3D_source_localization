"""
Networks of the csi pipeline: one branch, row encoder on the whole CSI of every waypoint, then a head across
the waypoints (src/charting/common/blocks.py) -> chart point z in R^odim. The network never sees the drone or
source positions.

Row encoders (model.row), the same weights on every row, rows of non usable waypoints zeroed after it:
    mlp     Linear -> ReLU -> LayerNorm -> Linear -> ReLU
    linear  one Linear (the token projection of a pure Transformer: row linear + head tf)
    cnn     32 channels (16 antennas x Re/Im) x 124 taps, 3 circular 1D convolutions along the delay
    array   2 channels (Re/Im) x 4 x 4 antenna grid x 124 taps, 3D convolutions (array geometry + delay)
Architectures of the experiments: mlp+mlp, cnn+cnn, linear+tf, cnn+mlp, cnn+tf, array+mlp, cnn+gru.
"""
import torch
import torch.nn as nn

from src.charting.common.blocks import SIZES, HEADS, LinkHead, Conv1dRows, mlp_rows, per_row

N_ANT = 16


class ArrayRows(nn.Module):
    def __init__(self, nt, sz):
        super().__init__()
        self.nt = nt
        nf = sz["nf"]
        self.c = nn.Sequential(
            nn.Conv3d(2, nf, (3, 3, 5), padding=(1, 1, 2)), nn.ReLU(),
            nn.Conv3d(nf, nf, (3, 3, 5), stride=(1, 1, 2), padding=(1, 1, 2)), nn.ReLU(),
            nn.Conv3d(nf, nf, (3, 3, 5), stride=(2, 2, 2), padding=(1, 1, 2)), nn.ReLU())
        n_out = self.c(torch.zeros(1, 2, 4, 4, nt)).numel()
        self.o = nn.Sequential(nn.Linear(n_out, sz["ro"]), nn.ReLU())

    def forward(self, v):
        return self.o(self.c(v.view(len(v), 2, 4, 4, self.nt)).flatten(1))


def row_encoder(kind, D, sz):
    nt = D // (2 * N_ANT)
    if kind == "mlp":
        return mlp_rows(D, sz)
    if kind == "linear":
        return nn.Linear(D, sz["ro"])
    if kind == "cnn":
        return Conv1dRows(2 * N_ANT, nt, sz)
    if kind == "array":
        return ArrayRows(nt, sz)
    raise ValueError(kind)


class Net(nn.Module):
    """forward(x (b, W, D), mk (b, W)) -> z (b, odim), [z], [row summaries]."""
    def __init__(self, D, W, row="cnn", head="mlp", size="M", odim=32, link_head=False):
        super().__init__()
        sz = SIZES[size]
        self.rows = row_encoder(row, D, sz)
        self.head = HEADS[head](W, sz, odim)
        self.link = LinkHead(W, sz["ro"], odim) if link_head else None

    def forward(self, x, mk):
        r = per_row(self.rows, x) * mk[..., None]
        z = self.head(r, mk)
        return z, [z], [r]
