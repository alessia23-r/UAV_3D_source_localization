"""Ablation on the number of waypoints (thin<k>): nested halvings of the 20 m grid, spread evenly, in flight order."""
import numpy as np
import pytest

from src.common.waypoints import check, lawn_subset, select, thin_levels


@pytest.mark.parametrize("scene,sizes", [("plain", [18, 9, 5]), ("rural", [30, 15, 8, 6]), ("urbandlr", [93, 48, 25, 14, 6])])
def test_levels(scene, sizes):
    q = np.load(f"scenes/{scene}/layouts/lawn.npz")["waypoints"]
    names = thin_levels(q)
    assert names == [f"thin{k}" for k in range(1, len(sizes) + 1)] and all(check(n) == n for n in names)
    base = list(lawn_subset(q, 20.0, 20.0))
    prev = set(base)
    for n, size in zip(names, sizes):
        k = select(q, n, f"{scene}_lawn")
        assert len(k) == size and set(k) <= prev                      # nested
        assert list(k) == [i for i in base if i in set(k)]            # in the order of lawn20x20
        prev = set(k)
    assert len(select(q, f"thin{len(sizes) + 1}")) <= 4               # the next level would have 4 or fewer


def test_spread():
    """The kept nodes of every level are evenly spaced: every one has its nearest kept neighbour at the same distance."""
    q = np.load("scenes/rural/layouts/lawn.npz")["waypoints"]
    for n, d in zip(thin_levels(q), [20 * np.sqrt(2), 40, 40 * np.sqrt(2), 80]):
        xy = q[select(q, n), :2]
        dist = np.linalg.norm(xy[:, None] - xy[None], axis=2) + np.eye(len(xy)) * 1e9
        assert np.allclose(dist.min(1), d, atol=0.6), n
