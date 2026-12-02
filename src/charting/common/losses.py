"""
Loss terms. Every term is switched on by the config (weights 0 = off).

  triplet  on squared chart distances, d_AB = |z_A - z_B|^2, d_AC = |z_A - z_C|^2:
           hinge     max(0, d_AB - d_AC + margin)
           softplus  log(1 + exp(d_AB - d_AC + margin))  (keeps pushing triplets already satisfied)
  aux      the same triplet on each branch chart (feat pipeline: covariance and ADP), weight loss.aux
  mv       multi view consistency: the chart point of every usable waypoint alone must match the chart
           point of the whole source, |z_sw - stopgrad(z_s)|^2 (same source, different waypoints)
"""
import torch
import torch.nn.functional as F


def triplet(z, n, margin=1.0, kind="hinge"):
    """z: chart points of [A; B; C], n triplets. Returns loss and the share of active triplets."""
    a, b, c = z[:n], z[n:2 * n], z[2 * n:]
    v = (a - b).pow(2).sum(1) - (a - c).pow(2).sum(1) + margin
    loss = F.softplus(v) if kind == "softplus" else torch.relu(v)
    return loss.mean(), (v > 0).float().mean()


def multi_view(net, z, rs, mk, n):
    """On the anchors only (first n rows); net.link is the LinkHead of src/charting/common/blocks.py."""
    zl, si, _ = net.link([r[:n] for r in rs], mk[:n])
    return (zl - z[:n][si].detach()).pow(2).sum(1).mean()
