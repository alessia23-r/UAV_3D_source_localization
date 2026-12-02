"""
Denser copies of scenario 1 and scenario 2 (DENSITY sources per m2 of free ground), all inside tmp/dense.
Scene files of scenes/<scenario>/ are linked into tmp/dense/scenes/<name>/, only the layout is rebuilt,
so nothing of the v3 pipeline is touched.
  variant dense   original lawnmower, more sources                       name <scenario>_dense
  variant circle  same sources as dense, circle at the centre of the area,
                  radius = shorter side / 3, one waypoint every WPS m       name <scenario>_circle
Outputs: data/datasets/<name>.npz and data/received/<name>_N1_P20.npz

    PYTHONPATH=. python -u tmp/dense/make_dense.py layout|gen|merge|received scenario1 [dense|circle]
    PART=i NPROC=n  with gen: one of n parallel parts (then merge)
    PYTHONPATH=. python -u tmp/dense/make_dense.py figure
"""
import os
import sys
from pathlib import Path

import numpy as np

MODE = sys.argv[1]
SC = sys.argv[2] if len(sys.argv) > 2 else None
VAR = sys.argv[3] if len(sys.argv) > 3 else "dense"
DENSITY = float(os.environ.get("DENSITY", 1.0))
WPS = float(os.environ.get("WPS", 10.0))
ROOT = Path.cwd()
BASE = ROOT / "tmp" / "dense" / "scenes"


def link_scene(sc, d):
    d.mkdir(parents=True, exist_ok=True)
    for f in (ROOT / "scenes" / sc).iterdir():
        if f.name.startswith("layout"):
            continue
        if not (d / f.name).exists():
            (d / f.name).symlink_to(f.resolve())


def circle_of(lawn):
    lo, hi = lawn[:, :2].min(0), lawn[:, :2].max(0)
    c, r = (lo + hi) / 2, (hi - lo).min() / 3
    n = int(round(2 * np.pi * r / WPS))
    a = np.arange(n) * 2 * np.pi / n
    return np.c_[c[0] + r * np.cos(a), c[1] + r * np.sin(a), np.full(n, lawn[0, 2])], c, r


if MODE == "figure":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(14, 6))
    for ax, sc in zip(axs, ("scenario1", "scenario2")):
        dn, ci = np.load(BASE / f"{sc}_dense" / "layout.npz"), np.load(BASE / f"{sc}_circle" / "layout.npz")
        s, wl, wc = dn["sources"], dn["waypoints"], ci["waypoints"]
        ax.scatter(s[:, 0], s[:, 1], s=0.3, c="0.6", label=f"sources ({len(s)})")
        ax.plot(wl[:, 0], wl[:, 1], "-o", ms=3, lw=1, c="tab:blue", label=f"lawnmower ({len(wl)} wp)")
        ax.plot(np.r_[wc[:, 0], wc[:1, 0]], np.r_[wc[:, 1], wc[:1, 1]], "-o", ms=4, lw=1.5, c="tab:red",
                label=f"circle ({len(wc)} wp)")
        ax.set_aspect("equal")
        ax.set_title(sc)
        ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=8)
    fig.tight_layout()
    out = ROOT / "tmp" / "dense" / "layouts.png"
    fig.savefig(out, dpi=130)
    print(f"saved {out}")
    sys.exit()

NEW = f"{SC}_{VAR}"
NEW_DIR = BASE / NEW

import src.dataset.scenarios as SCN  # noqa: E402


def new_dir(name):
    return NEW_DIR


if MODE == "layout":
    link_scene(SC, NEW_DIR)
    if VAR == "dense":
        if SC == "scenario1":
            import src.scene.make_layout_scenario1 as L
            L.N_SOURCES = int(round(DENSITY * 100.0 * 100.0))
        else:
            import src.scene.make_layout_scenario2 as L
            assert hasattr(L, "DENSITY") and hasattr(L, "SCENE_DIR")
            L.DENSITY = DENSITY
        L.SCENE_DIR = NEW_DIR
        L.main()
    else:
        dn = dict(np.load(BASE / f"{SC}_dense" / "layout.npz"))
        dn["waypoints"], c, r = circle_of(dn["waypoints"])
        np.savez(NEW_DIR / "layout.npz", **dn)
        print(f"circle centre {c.round(1)}, radius {r:.1f} m")
    lay = np.load(NEW_DIR / "layout.npz")
    print(f"{NEW}: {len(lay['sources'])} sources, {len(lay['waypoints'])} waypoints at {lay['waypoints'][0, 2]:g} m")

elif MODE == "gen":
    # PART i of NPROC: only the sources with index % NPROC == i, pairs already in the shards of a
    # previous single run are skipped; the parts are merged by MODE merge. Same code, same physics.
    import src.dataset.generate as G
    SCN.scene_dir = new_dir
    G.scene_dir = new_dir
    part = os.environ.get("PART")
    if part is None:
        G.main(SC, None, NEW)
    else:
        part, nproc = int(part), int(os.environ["NPROC"])
        done = set()
        for f in (G.OUT_DIR / f"{NEW}_shards").glob("shard_*.npz"):
            with np.load(f) as z:
                done |= set(zip(z["source_idx"].tolist(), z["waypoint_idx"].tolist()))
        pairs0 = G.pairs
        G.pairs = lambda S, W, md: [p for p in pairs0(S, W, md) if p[0] % nproc == part and p not in done]
        G.merge = lambda *a, **k: print(f"part {part} done")
        G.main(SC, None, f"{NEW}_p{part}")

elif MODE == "merge":
    import src.dataset.generate as G
    SCN.scene_dir = new_dir
    G.scene_dir = new_dir
    files = sorted(G.OUT_DIR.glob(f"{NEW}_shards/shard_*.npz")) + sorted(G.OUT_DIR.glob(f"{NEW}_p*_shards/shard_*.npz"))
    parts = [dict(np.load(f)) for f in files]
    data = {k: np.concatenate([p[k] for p in parts]) for k in G.KEYS}
    order = np.lexsort((data["waypoint_idx"], data["source_idx"]))
    data = {k: v[order] for k, v in data.items()}
    key = data["source_idx"].astype(np.int64) * 100000 + data["waypoint_idx"]
    assert len(np.unique(key)) == len(key), "duplicate pairs"
    S, W, heights = G.positions(SC)
    print(f"{len(files)} shards, {len(key)} pairs of {len(S) * len(W)}")
    assert len(key) == len(S) * len(W), "missing pairs"
    np.savez(G.OUT_DIR / f"{NEW}.npz", **data, heights_agl=heights, scenario=SC)
    print(f"merged -> {G.OUT_DIR / f'{NEW}.npz'}")

elif MODE == "received":
    import src.receiver.make_received as R
    eta = SCN.eta_db(SC)
    R.scenario_eta = lambda name: eta
    R.main(NEW, 1)