"""Receiver on a scenario traced in parts: the links are the right ones and do not depend on the number of processes."""
import numpy as np
import pytest

pytest.importorskip("sionna.rt")
from src.charting.common import data as D                                              # noqa: E402
from src.common.config import NOISE_FLOOR_W                                            # noqa: E402
from src.dataset import generate as G                                                  # noqa: E402
from src.receiver import make_received as R                                            # noqa: E402
from src.receiver.receiver import acquire, process                                     # noqa: E402

SC = "rural_circle"


@pytest.fixture
def traced(tmp_path, monkeypatch):
    """3 sources in 2 parts, with the shards cut inside a source."""
    for m in (G, R):
        monkeypatch.setattr(m, "OUT_DIR", tmp_path / m.__name__.split(".")[-1])
    monkeypatch.setattr(R, "IN_DIR", G.OUT_DIR)
    monkeypatch.setattr(G, "CHECKPOINT", 10)
    G.main(SC, 3, None, 1, 2)
    with pytest.raises(SystemExit):                                                    # a part is missing
        G.collect(SC, 3)
    G.main(SC, 3, None, 0, 2)
    G.collect(SC, 3)
    return tmp_path


def read():
    z = R.open_received(SC)
    return {k: np.array(z[k]) for k in (*z.z.files, *R.LARGE)}


def test_receiver_from_the_shards(traced):
    d = np.load(G.OUT_DIR / f"{SC}.npz")
    assert "iq" not in d.files and len(d["source_idx"]) == 63
    R.main(SC, workers=1)
    a = read()
    R.main(SC, workers=3)
    b = read()
    assert all(np.array_equal(a[k], b[k], equal_nan=a[k].dtype.kind in "fc") for k in a)
    assert not list(R.OUT_DIR.glob("*.tmp*"))
    n = 0
    for f in (G.OUT_DIR / f"{SC}_shards").rglob("shard_*.npz"):                        # every link against its own IQ
        z = np.load(f)
        for iq, s, w, q in zip(z["iq"], z["source_idx"], z["waypoint_idx"], z["drone_pos"]):
            k = int(np.flatnonzero((a["source_idx"] == s) & (a["waypoint_idx"] == w))[0])
            o = process(acquire(iq, np.random.default_rng([0, int(s), int(w)]), noise_w=NOISE_FLOOR_W))
            np.testing.assert_allclose(a["h_hat"][k], o["h_hat"], rtol=1e-4, atol=1e-6 * np.abs(o["h_hat"]).max())
            assert a["snr_db"][k] == pytest.approx(o["snr_db"]) and np.array_equal(a["drone_pos"][k], q)
            n += 1
    assert n == 63


def test_charting_reads_both_kinds(traced, monkeypatch):
    """The input matrix is the same from the large arrays apart and from one file."""
    from src.charting.feat import input as I
    R.main(SC, workers=1)
    a = read()
    out = []
    for kind in ("apart", "one"):
        if kind == "one":
            f = R.out_path(SC, 1)
            [R.large_path(f, k).unlink() for k in R.LARGE]
            np.savez(f, **a)
        monkeypatch.setattr(D, "CACHE", traced / kind)
        rec = D.load_received(SC)
        out.append((np.array(I.build(rec, SC, {})[0]), rec["mask"]))
    assert out[0][0].shape == (3, 21, I.D) and out[0][1].any()
    assert np.array_equal(out[0][0], out[1][0]) and np.array_equal(out[0][1], out[1][1])
