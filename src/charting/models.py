"""
Charting networks: one source matrix (W rows in the flight order, mask of the usable waypoints) -> chart
point z in R^odim. The network never sees the drone or source positions.

  row encoder  the same weights on every row (waypoint), rows of non usable waypoints zeroed after it
    mlp     Linear -> ReLU -> LayerNorm -> Linear -> ReLU
    linear  one Linear (the token projection of a pure Transformer)
    cnn     csi: 32 channels (16 antennas x Re/Im) x taps, 3 circular 1D convolutions along the delay
            feat: covariance as a 2 x 16 x 16 image (2D convolutions), ADP as 16 beams x taps (1D)
    array   csi only: 3D convolutions over the 4 x 4 antenna grid and the delay
  head         across the W row summaries
    mlp     concatenation in the waypoint order + mask -> MLP
    tf      Transformer, one token per waypoint + learned waypoint embedding, CLS token, masked
    cnn     circular 1D convolutions along the waypoints (closed circle trajectory), then a linear layer
    gru     bidirectional GRU along the waypoints, last states -> linear

Input "feat" has two branches (covariance and ADP), each with its encoder and head, fused into z; the
branch charts are returned too, for the auxiliary loss terms. Input "csi" has one branch.

Sizes (config model.size): S, M, L; M is the model of 01/12 (cnn_true).
"""
import numpy as np
import torch
import torch.nn as nn

SIZES = {
    "S": dict(nf=16, rh=128, ro=32, hh=256, h2=64, dm=128, tl=2, th=4, hg=64),
    "M": dict(nf=32, rh=256, ro=64, hh=512, h2=128, dm=256, tl=4, th=8, hg=128),
    "L": dict(nf=64, rh=512, ro=128, hh=1024, h2=256, dm=384, tl=6, th=8, hg=256),
}
N_ANT = 16
IU16 = np.triu_indices(N_ANT, 1)


def mlp_rows(din, sz):
    return nn.Sequential(nn.Linear(din, sz["rh"]), nn.ReLU(), nn.LayerNorm(sz["rh"]),
                         nn.Linear(sz["rh"], sz["ro"]), nn.ReLU())


def conv1d_stack(cin, nf):
    return nn.Sequential(
        nn.Conv1d(cin, nf, 5, padding=2, padding_mode="circular"), nn.ReLU(),
        nn.Conv1d(nf, nf, 5, stride=2, padding=2, padding_mode="circular"), nn.ReLU(),
        nn.Conv1d(nf, nf, 5, stride=2, padding=2, padding_mode="circular"), nn.ReLU())


class Conv1dRows(nn.Module):
    """(n, ch * nt) -> ch channels x nt taps -> 1D convolutions along the delay -> ro."""
    def __init__(self, ch, nt, sz):
        super().__init__()
        self.ch, self.nt = ch, nt
        self.c = conv1d_stack(ch, sz["nf"])
        n_out = self.c(torch.zeros(1, ch, nt)).numel()
        self.o = nn.Sequential(nn.Linear(n_out, sz["ro"]), nn.ReLU())

    def forward(self, v):
        return self.o(self.c(v.view(len(v), self.ch, self.nt)).flatten(1))


class ArrayRows(nn.Module):
    """csi row (2 x 16 x nt) -> 2 channels x 4 x 4 antennas x nt taps -> 3D convolutions -> ro."""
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
        x = v.view(len(v), 2, 4, 4, self.nt)
        return self.o(self.c(x).flatten(1))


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


def row_encoder(kind, part, din, sz):
    """kind: mlp | linear | cnn | array; part: csi | cov | adp."""
    if kind == "mlp":
        return mlp_rows(din, sz)
    if kind == "linear":
        return nn.Linear(din, sz["ro"])
    if kind == "cnn":
        if part == "csi":
            return Conv1dRows(2 * N_ANT, din // (2 * N_ANT), sz)
        if part == "cov":
            return CovRows(sz)
        return Conv1dRows(N_ANT, din // N_ANT, sz)
    if kind == "array":
        assert part == "csi", "array encoder only on the whole CSI"
        return ArrayRows(din // (2 * N_ANT), sz)
    raise ValueError(kind)


class MlpHead(nn.Module):
    def __init__(self, W, sz, odim):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(W * sz["ro"] + W, sz["hh"]), nn.ReLU(), nn.BatchNorm1d(sz["hh"]),
                               nn.Linear(sz["hh"], sz["h2"]), nn.ReLU(), nn.BatchNorm1d(sz["h2"]),
                               nn.Linear(sz["h2"], odim))

    def forward(self, r, mk):
        return self.f(torch.cat([r.flatten(1), mk], 1))


class TfHead(nn.Module):
    def __init__(self, W, sz, odim):
        super().__init__()
        dm = sz["dm"]
        self.U = nn.Linear(sz["ro"], dm)
        self.uw = nn.Parameter(0.02 * torch.randn(1, W, dm))
        self.cls = nn.Parameter(0.02 * torch.randn(1, 1, dm))
        layer = nn.TransformerEncoderLayer(dm, sz["th"], 2 * dm, 0.1, activation="gelu", batch_first=True,
                                           norm_first=True)
        self.tf = nn.TransformerEncoder(layer, sz["tl"], enable_nested_tensor=False)
        self.out = nn.Sequential(nn.LayerNorm(dm), nn.Linear(dm, dm), nn.GELU(), nn.Linear(dm, odim))

    def forward(self, r, mk):
        t = torch.cat([self.cls.expand(len(r), -1, -1), self.U(r) + self.uw], 1)
        pad = torch.cat([torch.zeros_like(mk[:, :1]), 1 - mk], 1) > 0.5          # True = ignore
        return self.out(self.tf(t, src_key_padding_mask=pad)[:, 0])


class CnnHead(nn.Module):
    """Circular 1D convolutions along the waypoints, input channels = row summary + mask bit."""
    def __init__(self, W, sz, odim):
        super().__init__()
        nf = sz["nf"] * 2
        self.c = nn.Sequential(nn.Conv1d(sz["ro"] + 1, nf, 3, padding=1, padding_mode="circular"), nn.ReLU(),
                               nn.Conv1d(nf, nf, 3, padding=1, padding_mode="circular"), nn.ReLU())
        self.o = nn.Sequential(nn.Linear(nf * W, sz["h2"]), nn.ReLU(), nn.Linear(sz["h2"], odim))

    def forward(self, r, mk):
        x = torch.cat([r, mk[..., None]], 2).transpose(1, 2)                      # (b, ro + 1, W)
        return self.o(self.c(x).flatten(1))


class GruHead(nn.Module):
    def __init__(self, W, sz, odim):
        super().__init__()
        self.g = nn.GRU(sz["ro"] + 1, sz["hg"], batch_first=True, bidirectional=True)
        self.o = nn.Sequential(nn.Linear(2 * sz["hg"], sz["h2"]), nn.ReLU(), nn.Linear(sz["h2"], odim))

    def forward(self, r, mk):
        _, h = self.g(torch.cat([r, mk[..., None]], 2))
        return self.o(torch.cat([h[0], h[1]], 1))


HEADS = dict(mlp=MlpHead, tf=TfHead, cnn=CnnHead, gru=GruHead)


def per_row(enc, x):
    b, w, d = x.shape
    return enc(x.reshape(b * w, d)).view(b, w, -1)


class Branch(nn.Module):
    def __init__(self, row, head, part, din, W, sz, odim):
        super().__init__()
        self.rows = row_encoder(row, part, din, sz)
        self.head = HEADS[head](W, sz, odim)

    def forward(self, x, mk):
        r = per_row(self.rows, x) * mk[..., None]
        return self.head(r, mk), r


class ChartNet(nn.Module):
    """forward(x (b, W, D), mk (b, W)) -> z (b, odim), branch charts, row summaries of each branch."""
    def __init__(self, kind, D, W, row="cnn", head="mlp", size="M", odim=32, link_head=False):
        super().__init__()
        sz = SIZES[size]
        self.kind = kind
        if kind == "csi":
            self.parts = [("csi", slice(0, D))]
        elif kind == "feat":
            self.parts = [("cov", slice(0, 256)), ("adp", slice(256, D))]
        else:
            raise ValueError(kind)
        self.branches = nn.ModuleList([Branch(row, head, p, sl.stop - sl.start, W, sz, odim) for p, sl in self.parts])
        self.fusion = nn.Sequential(nn.Linear(len(self.parts) * odim, 64), nn.ReLU(),
                                    nn.Linear(64, odim)) if len(self.parts) > 1 else None
        self.link = None
        if link_head:                                   # l_mv: every waypoint alone -> chart point
            self.wemb = nn.Embedding(W, 8)
            self.link = nn.Sequential(nn.Linear(len(self.parts) * sz["ro"] + 8, 128), nn.ReLU(), nn.Linear(128, odim))

    def forward(self, x, mk):
        zs, rs = [], []
        for (_, sl), br in zip(self.parts, self.branches):
            z, r = br(x[..., sl], mk)
            zs.append(z)
            rs.append(r)
        z = zs[0] if self.fusion is None else self.fusion(torch.cat(zs, 1))
        return z, zs, rs

    def link_points(self, rs, mk):
        """Chart point of every usable link alone: (n_links, odim) and its (source in batch, waypoint)."""
        si, wi = torch.nonzero(mk > 0, as_tuple=True)
        u = torch.cat([r[si, wi] for r in rs] + [self.wemb(wi)], 1)
        return self.link(u), si, wi


def n_params(net):
    return sum(p.numel() for p in net.parameters())
