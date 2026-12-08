"""Ray tracing split in parts: the blocks cover every source once, the links are the same as with one process."""
import numpy as np
import pytest

pytest.importorskip("sionna.rt")
from src.dataset import generate as G                                                  # noqa: E402


@pytest.mark.parametrize("n,parts", [(55229, 20), (55229, 64), (7, 3), (3, 5)])
def test_blocks(n, parts):
    b = [G.block(n, p, parts) for p in range(parts)]
    assert b[0][0] == 0 and b[-1][1] == n and all(x[1] == y[0] for x, y in zip(b, b[1:]))
    size = [y - x for x, y in b]
    assert max(size) - min(size) <= 1
    with pytest.raises(ValueError):
        G.block(n, parts, parts)


def test_parts_give_the_same_links(tmp_path, monkeypatch):
    """3 sources: one process, against 2 parts; then nothing is left to do, also with another number of parts."""
    monkeypatch.setattr(G, "OUT_DIR", tmp_path)
    monkeypatch.setattr(G, "CHECKPOINT", 10)
    G.main("rural_circle", 3, "one")
    for p in (1, 0):
        G.main("rural_circle", 3, "two", p, 2)
    assert not (tmp_path / "two.npz").exists()
    n = len(list((tmp_path / "two_shards").rglob("shard_*.npz")))
    G.main("rural_circle", 3, "two", 2, 3)
    assert len(list((tmp_path / "two_shards").rglob("shard_*.npz"))) == n
    G.main("rural_circle", 3, "two")                                                   # no pair left: only the merge
    a, b = np.load(tmp_path / "one.npz"), np.load(tmp_path / "two.npz")
    assert set(a.files) == set(b.files) and len(a["iq"]) == 3 * 21
    for k in ("source_idx", "waypoint_idx", "source_pos", "drone_pos", "num_paths"):
        np.testing.assert_array_equal(a[k], b[k], err_msg=k)
    norm = lambda x: np.linalg.norm(x.reshape(len(x), -1).astype(complex), axis=1)     # noqa: E731
    assert (norm(a["iq"] - b["iq"]) <= 0.05 * norm(a["iq"])).all()                     # Sionna: two equal runs differ a little


def test_restart_of_a_part(tmp_path, monkeypatch):
    """A part stopped halfway goes on from the last saved shard."""
    monkeypatch.setattr(G, "OUT_DIR", tmp_path)
    monkeypatch.setattr(G, "CHECKPOINT", 8)
    real, calls = G.link_iq, []

    def stop(*a):
        calls.append(1)
        if len(calls) == 12:
            raise KeyboardInterrupt
        return real(*a)

    monkeypatch.setattr(G, "link_iq", stop)
    with pytest.raises(KeyboardInterrupt):
        G.main("rural_circle", 2, "x", 0, 2)
    assert len(G.pairs_done(tmp_path / "x_shards")) == 8
    G.main("rural_circle", 2, "x", 0, 2)
    assert len(G.pairs_done(tmp_path / "x_shards")) == 21 and len(calls) == 12 + 13
