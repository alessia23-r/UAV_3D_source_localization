"""
Networks of the csi pipeline: one branch, row encoder on the whole CSI of every waypoint, then a head across
the waypoints (src/charting/common/blocks.py) -> chart point z in R^odim. The network never sees the drone or
source positions.

Row encoders (model.row), the same weights on every row, only on the usable waypoints, zeros on the others:
    mlp     Linear -> ReLU -> LayerNorm -> Linear -> ReLU
    linear  one Linear (the token projection of a pure Transformer: row linear + head tf)
    cnn     32 channels (16 antennas x Re/Im) x 124 taps, 3 circular 1D convolutions along the delay
    array   2 channels (Re/Im) x 4 x 4 antenna grid x 124 taps, 3D convolutions (array geometry + delay)
Architectures of the experiments (the same 7 in the feat pipeline): mlp_mlp, cnn_cnn, linear_tf (Transformer),
cnn_mlp, cnn_tf, cnn_gru, array_mlp; every one in size S, M, L.
"""
import torch.nn as nn

from src.charting.common.blocks import sizes, HEADS, LinkHead, ArrayRows, Conv1dRows, mlp_rows, per_row

N_ANT = 16


def row_encoder(kind, D, sz):
    nt = D // (2 * N_ANT)
    if kind == "mlp":
        return mlp_rows(D, sz)
    if kind == "linear":
        return nn.Linear(D, sz["ro"])
    if kind == "none":                                                  # no row encoder: the raw rows go to the head
        return nn.Identity()
    if kind == "cnn":
        return Conv1dRows(2 * N_ANT, nt, sz)
    if kind == "array":
        return ArrayRows(2, nt, sz)
    raise ValueError(kind)


class Net(nn.Module):
    """forward(x (b, W, D), mk (b, W)) -> z (b, odim), [z], [row summaries]."""
    def __init__(self, D, W, row="cnn", head="mlp", size="M", odim=32, link_head=False, dims=None):
        super().__init__()
        sz = sizes(size, dims)
        if row == "none":                                               # flat: head on all W x D numbers
            sz = dict(sz, ro=D)
        self.rows = row_encoder(row, D, sz)
        self.head = HEADS[head](W, sz, odim)
        self.link = LinkHead(W, sz["ro"], odim) if link_head else None

    def forward(self, x, mk):
        r = per_row(self.rows, x, mk)
        z = self.head(r, mk)
        return z, [z], [r]
