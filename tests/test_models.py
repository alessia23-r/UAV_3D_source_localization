import itertools

import pytest
import torch

from src.charting.csi import models as CSI
from src.charting.feat import models as FEAT

W, D_CSI, D_FEAT = 21, 2 * 16 * 124, 2240


def mask(b):
    mk = (torch.rand(b, W) > 0.3).float()
    mk[0] = 0
    mk[0, 3] = 1
    return mk


@pytest.mark.parametrize("row,head", list(itertools.product(["mlp", "linear", "cnn", "array"], ["mlp", "tf", "cnn", "gru"])))
def test_csi_shapes(row, head):
    net = CSI.Net(D_CSI, W, row, head, "S", 32, link_head=True)
    mk = mask(6)
    z, zs, rs = net(torch.randn(6, W, D_CSI), mk)
    assert z.shape == (6, 32) and len(zs) == 1
    zl, si, wi = net.link(rs, mk)
    assert zl.shape == (int(mk.sum()), 32)


@pytest.mark.parametrize("row,head", list(itertools.product(["mlp", "linear", "cnn", "array"], ["mlp", "tf", "cnn", "gru"])))
def test_feat_two_branches(row, head):
    net = FEAT.Net(D_FEAT, W, row, head, "S", 32, link_head=True)
    mk = mask(4)
    z, zs, rs = net(torch.randn(4, W, D_FEAT), mk)
    assert z.shape == (4, 32) and len(zs) == 2
    zl, _, _ = net.link(rs, mk)
    assert zl.shape == (int(mk.sum()), 32)


@pytest.mark.parametrize("Net,D", [(CSI.Net, D_CSI), (FEAT.Net, D_FEAT)])
def test_masked_rows_do_not_matter(Net, D):
    net = Net(D, W, "cnn", "mlp", "S", 32).eval()
    x = torch.randn(3, W, D)
    mk = torch.ones(3, W)
    mk[:, 5:9] = 0
    x2 = x.clone()
    x2[:, 5:9] = torch.randn(3, 4, D)
    with torch.no_grad():
        assert torch.allclose(net(x, mk)[0], net(x2, mk)[0], atol=1e-5)
