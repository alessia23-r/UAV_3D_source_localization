"""
Building blocks shared by the network of both pipelines.

Sizes (config model.size): S, M, L; M is the model of 01/12.
Heads, across the W row summaries (one per waypoint, in the flight order):
    mlp   concatenation in the waypoint order + mask -> MLP
    tf    Transformer, one token per waypoint + learned waypoint embedding, CLS token, masked
    cnn   circular 1D convolutions along the waypoints (closed circle trajectory), then a linear layer
    gru   bidirectional GRU along the waypoints, last states -> linear
    lstm  bidirectional LSTM along the waypoints (as gru, with a cell memory too), last states -> linear
"""
import torch
import torch.nn as nn

SIZES = {
    "S": dict(nf=16, rh=128, ro=32, hh=256, h2=64, dm=128, tl=2, th=4, hg=64),
    "M": dict(nf=32, rh=256, ro=64, hh=512, h2=128, dm=256, tl=4, th=8, hg=128),
    "L": dict(nf=64, rh=512, ro=128, hh=1024, h2=256, dm=384, tl=6, th=8, hg=256),
}


def n_params(net):
    return sum(p.numel() for p in net.parameters())


def per_row(enc, x):
    """The same encoder on every row: (b, W, d) -> (b, W, ro)."""
    b, w, d = x.shape
    return enc(x.reshape(b * w, d)).view(b, w, -1)


def mlp_rows(din, sz):
    return nn.Sequential(nn.Linear(din, sz["rh"]), nn.ReLU(), nn.LayerNorm(sz["rh"]),
                         nn.Linear(sz["rh"], sz["ro"]), nn.ReLU())


class ArrayRows(nn.Module):
    """(n, ch * 16 * nt) -> ch channels x 4 x 4 grid (antennas or DFT beams) x nt taps -> 3D convolutions -> ro."""
    def __init__(self, ch, nt, sz):
        super().__init__()
        self.ch, self.nt = ch, nt
        nf = sz["nf"]
        self.c = nn.Sequential(
            nn.Conv3d(ch, nf, (3, 3, 5), padding=(1, 1, 2)), nn.ReLU(),
            nn.Conv3d(nf, nf, (3, 3, 5), stride=(1, 1, 2), padding=(1, 1, 2)), nn.ReLU(),
            nn.Conv3d(nf, nf, (3, 3, 5), stride=(2, 2, 2), padding=(1, 1, 2)), nn.ReLU())
        n_out = self.c(torch.zeros(1, ch, 4, 4, nt)).numel()
        self.o = nn.Sequential(nn.Linear(n_out, sz["ro"]), nn.ReLU())

    def forward(self, v):
        return self.o(self.c(v.view(len(v), self.ch, 4, 4, self.nt)).flatten(1))


class Conv1dRows(nn.Module):
    """(n, ch * nt) -> ch channels x nt taps -> 3 circular 1D convolutions along the delay -> ro."""
    def __init__(self, ch, nt, sz):
        super().__init__()
        self.ch, self.nt = ch, nt
        nf = sz["nf"]
        self.c = nn.Sequential(
            nn.Conv1d(ch, nf, 5, padding=2, padding_mode="circular"), nn.ReLU(),
            nn.Conv1d(nf, nf, 5, stride=2, padding=2, padding_mode="circular"), nn.ReLU(),
            nn.Conv1d(nf, nf, 5, stride=2, padding=2, padding_mode="circular"), nn.ReLU())
        n_out = self.c(torch.zeros(1, ch, nt)).numel()
        self.o = nn.Sequential(nn.Linear(n_out, sz["ro"]), nn.ReLU())

    def forward(self, v):
        return self.o(self.c(v.view(len(v), self.ch, self.nt)).flatten(1))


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


class LstmHead(nn.Module):
    def __init__(self, W, sz, odim):
        super().__init__()
        self.g = nn.LSTM(sz["ro"] + 1, sz["hg"], batch_first=True, bidirectional=True)
        self.o = nn.Sequential(nn.Linear(2 * sz["hg"], sz["h2"]), nn.ReLU(), nn.Linear(sz["h2"], odim))

    def forward(self, r, mk):
        _, (h, _) = self.g(torch.cat([r, mk[..., None]], 2))
        return self.o(torch.cat([h[0], h[1]], 1))


HEADS = dict(mlp=MlpHead, tf=TfHead, cnn=CnnHead, gru=GruHead, lstm=LstmHead)


class LinkHead(nn.Module):
    """Multi view (loss mv): the chart point of every usable waypoint alone, from its row summaries."""
    def __init__(self, W, din, odim):
        super().__init__()
        self.wemb = nn.Embedding(W, 8)
        self.f = nn.Sequential(nn.Linear(din + 8, 128), nn.ReLU(), nn.Linear(128, odim))

    def forward(self, rs, mk):
        si, wi = torch.nonzero(mk > 0, as_tuple=True)
        return self.f(torch.cat([r[si, wi] for r in rs] + [self.wemb(wi)], 1)), si, wi
