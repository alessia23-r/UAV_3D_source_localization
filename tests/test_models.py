import itertools

import pytest
import torch

from src.charting.models import ChartNet

W = 21


@pytest.mark.parametrize("row,head,size", list(itertools.product(["mlp", "linear", "cnn", "array"],
                                                                  ["mlp", "tf", "cnn", "gru"], ["S"])))
def test_csi_shapes(row, head, size):
    net = ChartNet("csi", 2 * 16 * 124, W, row, head, size, 32, link_head=True)
    x = torch.randn(6, W, 2 * 16 * 124)
    mk = (torch.rand(6, W) > 0.3).float()
    mk[0] = 0
    mk[0, 3] = 1
    z, zs, rs = net(x, mk)
    assert z.shape == (6, 32) and len(zs) == 1
    zl, si, wi = net.link_points(rs, mk)
    assert zl.shape == (int(mk.sum()), 32)


@pytest.mark.parametrize("row", ["mlp", "cnn"])
def test_feat_two_branches(row):
    net = ChartNet("feat", 2240, W, row, "mlp", "S", 32)
    z, zs, _ = net(torch.randn(4, W, 2240), torch.ones(4, W))
    assert z.shape == (4, 32) and len(zs) == 2


def test_masked_rows_do_not_matter():
    net = ChartNet("csi", 2 * 16 * 124, W, "cnn", "mlp", "S", 32).eval()
    x = torch.randn(3, W, 2 * 16 * 124)
    mk = torch.ones(3, W)
    mk[:, 5:9] = 0
    x2 = x.clone()
    x2[:, 5:9] = torch.randn(3, 4, 2 * 16 * 124)
    with torch.no_grad():
        assert torch.allclose(net(x, mk)[0], net(x2, mk)[0], atol=1e-5)
