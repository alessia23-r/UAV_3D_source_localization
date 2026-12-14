"""
Building blocks shared by the network of both pipelines.

Sizes (config model.size): S, M, L; M is the model of 01/12. Single values can be changed with config model.dims,
e.g. {"nf": 64, "gl": 2} (the tuning does this):
    nf  filters of the convolutions         ro  summary of one waypoint          kt  kernel along the delay (odd)
    hh  mlp head, neurons of layer 1        nl  mlp head, linear layers (2, 3, 4)
    hg  gru and lstm, memory per direction  gl  gru and lstm, layers
    dm, tl, th  Transformer width (a multiple of th), layers, attention heads
    pool  Transformer output: cls or mean (over the usable waypoints)
    act   relu or gelu everywhere (None: relu, gelu in the Transformer)
    drop  dropout, only in the head (None: 0, 0.1 in the Transformer)
Heads, across the W row summaries (one per waypoint, in the flight order):
    mlp   concatenation in the waypoint order + mask -> MLP
    tf    Transformer, one token per waypoint + learned waypoint embedding, CLS token, masked
    cnn   circular 1D convolutions along the waypoints (closed circle trajectory), then a linear layer
    gru   bidirectional GRU along the waypoints, last states -> linear
    lstm  bidirectional LSTM along the waypoints (as gru, with a cell memory too), last states -> linear
"""
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

SIZES = {
    "S": dict(nf=16, rh=128, ro=32, hh=256, h2=64, dm=128, tl=2, th=4, hg=64),
    "M": dict(nf=32, rh=256, ro=64, hh=512, h2=128, dm=256, tl=4, th=8, hg=128),
    "L": dict(nf=64, rh=512, ro=128, hh=1024, h2=256, dm=384, tl=6, th=8, hg=256),
}


COMMON = dict(kt=5, nl=3, gl=1, pool="cls", act=None, drop=None)
ACT = dict(relu=nn.ReLU, gelu=nn.GELU)


def sizes(size, dims=None):
    """Values of a size with the changes of model.dims."""
    sz = dict(SIZES[size], **COMMON)
    unknown = set(dims or {}) - set(sz)
    if unknown:
        raise ValueError(f"model.dims: unknown {sorted(unknown)}, expected some of {sorted(sz)}")
    return dict(sz, **(dims or {}))


def act(sz, default="relu"):
    return ACT[sz["act"] or default]()


def drop(sz):
    """Dropout layer of a head, none when it is off."""
    return [nn.Dropout(sz["drop"])] if sz["drop"] else []


def n_params(net):
    return sum(p.numel() for p in net.parameters())


ROW_CHUNK = 4096    # rows of one piece of per_row (memory of one piece: about 2 MB per row with nf 64)


def per_row(enc, x, mk, chunk=None):
    """The same encoder on every usable row (mk > 0), zeros on the others: (b, W, d) -> (b, W, ro).
    With many rows (urbandlr: W = 190, batch 512 x 3, about 150000 rows) the activations of the convolutions do not fit
    in the GPU, so the rows go in pieces of chunk rows. In the training every piece is checkpointed: only its output is
    kept and the backward computes the piece again, so the memory is the one of a single piece and the numbers are the
    same (the row encoders have no dropout and no batch norm); the cost is one more forward of the rows."""
    u = mk > 0
    xu = x[u]
    c = chunk or ROW_CHUNK
    if len(xu) <= c:
        r = enc(xu)
    else:
        grad = torch.is_grad_enabled() and any(q.requires_grad for q in enc.parameters())
        r = torch.cat([checkpoint(enc, v, use_reentrant=False) if grad else enc(v) for v in xu.split(c)])
    out = r.new_zeros((*mk.shape, r.shape[-1]))
    out[u] = r
    return out


def mlp_rows(din, sz):
    return nn.Sequential(nn.Linear(din, sz["rh"]), act(sz), nn.LayerNorm(sz["rh"]),
                         nn.Linear(sz["rh"], sz["ro"]), act(sz))


class ArrayRows(nn.Module):
    """(n, ch * 16 * nt) -> ch channels x 4 x 4 grid (antennas or DFT beams) x nt taps -> 3D convolutions -> ro."""
    def __init__(self, ch, nt, sz):
        super().__init__()
        self.ch, self.nt = ch, nt
        nf, k, p = sz["nf"], (3, 3, sz["kt"]), (1, 1, sz["kt"] // 2)
        self.c = nn.Sequential(
            nn.Conv3d(ch, nf, k, padding=p), act(sz),
            nn.Conv3d(nf, nf, k, stride=(1, 1, 2), padding=p), act(sz),
            nn.Conv3d(nf, nf, k, stride=(2, 2, 2), padding=p), act(sz))
        n_out = self.c(torch.zeros(1, ch, 4, 4, nt)).numel()
        self.o = nn.Sequential(nn.Linear(n_out, sz["ro"]), act(sz))

    def forward(self, v):
        return self.o(self.c(v.view(len(v), self.ch, 4, 4, self.nt)).flatten(1))


class Conv1dRows(nn.Module):
    """(n, ch * nt) -> ch channels x nt taps -> 3 circular 1D convolutions along the delay -> ro."""
    def __init__(self, ch, nt, sz):
        super().__init__()
        self.ch, self.nt = ch, nt
        nf, k, p = sz["nf"], sz["kt"], sz["kt"] // 2
        self.c = nn.Sequential(
            nn.Conv1d(ch, nf, k, padding=p, padding_mode="circular"), act(sz),
            nn.Conv1d(nf, nf, k, stride=2, padding=p, padding_mode="circular"), act(sz),
            nn.Conv1d(nf, nf, k, stride=2, padding=p, padding_mode="circular"), act(sz))
        n_out = self.c(torch.zeros(1, ch, nt)).numel()
        self.o = nn.Sequential(nn.Linear(n_out, sz["ro"]), act(sz))

    def forward(self, v):
        return self.o(self.c(v.view(len(v), self.ch, self.nt)).flatten(1))


class MlpHead(nn.Module):
    """Hidden layers: hh (nl 2), hh and hh/4 (nl 3), hh, hh/2 and hh/4 (nl 4)."""
    def __init__(self, W, sz, odim):
        super().__init__()
        hh = sz["hh"]
        layers, d = [], W * sz["ro"] + W
        for h in {2: [hh], 3: [hh, hh // 4], 4: [hh, hh // 2, hh // 4]}[sz["nl"]]:
            layers += [nn.Linear(d, h), act(sz), nn.BatchNorm1d(h), *drop(sz)]
            d = h
        self.f = nn.Sequential(*layers, nn.Linear(d, odim))

    def forward(self, r, mk):
        return self.f(torch.cat([r.flatten(1), mk], 1))


class TfHead(nn.Module):
    def __init__(self, W, sz, odim):
        super().__init__()
        dm, p = sz["dm"], 0.1 if sz["drop"] is None else sz["drop"]
        self.pool = sz["pool"]
        assert self.pool in ("cls", "mean"), self.pool
        self.U = nn.Linear(sz["ro"], dm)
        self.uw = nn.Parameter(0.02 * torch.randn(1, W, dm))
        self.cls = nn.Parameter(0.02 * torch.randn(1, 1, dm))
        layer = nn.TransformerEncoderLayer(dm, sz["th"], 2 * dm, p, activation=sz["act"] or "gelu", batch_first=True,
                                           norm_first=True)
        self.tf = nn.TransformerEncoder(layer, sz["tl"], enable_nested_tensor=False)
        self.out = nn.Sequential(nn.LayerNorm(dm), nn.Linear(dm, dm), act(sz, "gelu"), nn.Linear(dm, odim))

    def forward(self, r, mk):
        t = torch.cat([self.cls.expand(len(r), -1, -1), self.U(r) + self.uw], 1)
        pad = torch.cat([torch.zeros_like(mk[:, :1]), 1 - mk], 1) > 0.5          # True = ignore
        h = self.tf(t, src_key_padding_mask=pad)
        if self.pool == "cls":
            return self.out(h[:, 0])
        return self.out((h[:, 1:] * mk[..., None]).sum(1) / mk.sum(1, keepdim=True).clamp(min=1))


class CnnHead(nn.Module):
    """Circular 1D convolutions along the waypoints, input channels = row summary + mask bit."""
    def __init__(self, W, sz, odim):
        super().__init__()
        nf = sz["nf"] * 2
        self.c = nn.Sequential(nn.Conv1d(sz["ro"] + 1, nf, 3, padding=1, padding_mode="circular"), act(sz),
                               nn.Conv1d(nf, nf, 3, padding=1, padding_mode="circular"), act(sz))
        self.o = nn.Sequential(nn.Linear(nf * W, sz["h2"]), act(sz), *drop(sz), nn.Linear(sz["h2"], odim))

    def forward(self, r, mk):
        x = torch.cat([r, mk[..., None]], 2).transpose(1, 2)                      # (b, ro + 1, W)
        return self.o(self.c(x).flatten(1))


class GruHead(nn.Module):
    RNN = nn.GRU

    def __init__(self, W, sz, odim):
        super().__init__()
        hg, gl = sz["hg"], sz["gl"]
        self.g = self.RNN(sz["ro"] + 1, hg, gl, batch_first=True, bidirectional=True,
                          dropout=(sz["drop"] or 0.0) if gl > 1 else 0.0)                # between the layers
        self.o = nn.Sequential(nn.Linear(2 * hg, hg), act(sz), *drop(sz), nn.Linear(hg, odim))

    def forward(self, r, mk):
        _, h = self.g(torch.cat([r, mk[..., None]], 2))
        h = h[0] if isinstance(h, tuple) else h                                          # lstm: (h, c)
        return self.o(torch.cat([h[-2], h[-1]], 1))                                      # last layer, both directions


class LstmHead(GruHead):
    RNN = nn.LSTM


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
