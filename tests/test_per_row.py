"""per_row in pieces (checkpointed in the training): same outputs and same gradients as all the rows at once, less memory."""
import itertools

import pytest
import torch
import torch.nn as nn

from src.charting.common import blocks
from src.charting.common.blocks import ArrayRows, per_row, sizes
from src.charting.csi import models as CSI
from src.charting.feat import models as FEAT

W, D_CSI, D_FEAT = 21, 2 * 16 * 124, 2240


def grads(net):
    return [q.grad.clone() for q in net.parameters() if q.grad is not None]


def run(net, x, mk):
    net.zero_grad()
    z, zs, _ = net(x, mk)
    (z.square().sum() + sum(t.square().sum() for t in zs)).backward()
    return z.detach(), grads(net)


@pytest.mark.parametrize("Net,D,row", [(N, D, r) for (N, D), r in itertools.product([(CSI.Net, D_CSI), (FEAT.Net, D_FEAT)],
                                                                                      ["array", "cnn", "mlp"])])
def test_pieces_same_numbers(Net, D, row, monkeypatch):
    torch.manual_seed(0)
    net = Net(D, W, row, "gru", "S", 32).double()
    mk = (torch.rand(8, W) > 0.3).double()
    x = torch.randn(8, W, D, dtype=torch.double)
    z0, g0 = run(net, x, mk)
    monkeypatch.setattr(blocks, "ROW_CHUNK", 7)                     # about 120 usable rows -> many pieces
    z1, g1 = run(net, x, mk)
    assert torch.allclose(z0, z1, atol=1e-10)
    assert len(g0) == len(g1) and all(torch.allclose(a, b, atol=1e-9) for a, b in zip(g0, g1))


def test_no_grad_and_no_parameters():
    enc = ArrayRows(2, 124, sizes("S"))
    x, mk = torch.randn(5, W, D_CSI), (torch.rand(5, W) > 0.3).float()
    with torch.no_grad():
        assert torch.allclose(per_row(enc, x, mk), per_row(enc, x, mk, chunk=4), atol=1e-6)
    assert torch.equal(per_row(nn.Identity(), x, mk, chunk=4), per_row(nn.Identity(), x, mk))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_less_memory_on_gpu():
    enc = ArrayRows(2, 124, sizes("S", {"nf": 64})).cuda()
    x = torch.randn(64, 190, D_CSI, device="cuda")
    mk = torch.ones(64, 190, device="cuda")

    def peak(chunk):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        per_row(enc, x, mk, chunk).square().sum().backward()
        return torch.cuda.max_memory_allocated()

    assert peak(1024) < 0.5 * peak(10 ** 9)
