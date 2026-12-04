"""
Geometric line of sight of every link of a scenario, before the ray tracing: the straight segment from the source to
the drone waypoint, blocked or not by the scene (terrain, buildings, windows) with a Mitsuba ray test. It takes
seconds and is used to choose the trajectories; where the ray tracing dataset exists, its LoS (a direct path found,
src/charting/common/data.los_matrix) is the reference and the two are compared (--check).

    python -m src.scene.nlos plain_lawn rural_lawn urbansynth_lawn rural_circle --check

Output results/scenes/los_<scenario>.npz: los (S, W) bool, waypoints (W, 3) of the layout. Printed per scenario and
per waypoint subset (all, the named subsets of the layout, half_right for the circle): the share of NLoS links, of
sources with no LoS waypoint and of sources with fewer than 4 LoS waypoints (MUSIC4 needs 4).
"""
import argparse
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "scenes"


def los(name, chunk=2_000_000):
    """(S, W) True where the straight segment from source to waypoint hits nothing."""
    import mitsuba as mi
    from src.dataset.scenarios import build_scene
    from src.dataset.generate import positions
    S, W, _ = positions(name)
    scene = build_scene(name).mi_scene
    i, j = np.divmod(np.arange(len(S) * len(W)), len(W))
    free = np.zeros(len(i), bool)
    for a in range(0, len(i), chunk):
        s, w = S[i[a:a + chunk]], W[j[a:a + chunk]]
        d = w - s
        L = np.linalg.norm(d, axis=1)
        d = d / L[:, None]
        ray = mi.Ray3f(mi.Point3f(*s.T.astype(np.float32)), mi.Vector3f(*d.T.astype(np.float32)))
        ray.maxt = mi.Float((L * (1 - 1e-4)).astype(np.float32))
        free[a:a + chunk] = ~np.array(scene.ray_test(ray), bool)
    return free.reshape(len(S), len(W))


def subsets(name, q):
    """Waypoint subsets to report: all, the named subsets of the layout, half_right for a circle."""
    from src.common.waypoints import select, NAMED
    from src.scene.layout import make
    z = np.load(make(name))
    out = {"all": np.arange(len(q))}
    out.update({k: select(q, k, name) for k in NAMED if k in z.files})
    if "circle" in name:
        out["half_right"] = select(q, "half_right")
    return out


def report(name, L, q):
    for k, keep in subsets(name, q).items():
        l = L[:, keep]
        n = l.sum(1)
        print(f"  {name:22s} {k:10s} W={len(keep):4d}  NLoS links {100 * (1 - l.mean()):5.1f}%  "
              f"sources without LoS {100 * (n == 0).mean():5.1f}%  with < 4 LoS {100 * (n < 4).mean():5.1f}%")


def check(name, L):
    """Agreement with the LoS of the ray tracing dataset, if it exists."""
    f = ROOT / "data" / "datasets" / f"{name}.npz"
    if not f.exists():
        print(f"  {name}: no dataset, no check")
        return
    from src.charting.common.data import los_matrix
    R = los_matrix(name, *L.shape)
    print(f"  {name}: agreement with the ray tracing {100 * (R == L).mean():.2f}%  "
          f"(geometric LoS, traced NLoS {100 * (L & ~R).mean():.2f}%, geometric NLoS, traced LoS {100 * (~L & R).mean():.2f}%)")


def main(names, do_check=False):
    from src.scene.layout import make
    OUT.mkdir(parents=True, exist_ok=True)
    for name in names:
        L = los(name)
        q = np.load(make(name))["waypoints"]
        np.savez(OUT / f"los_{name}.npz", los=L, waypoints=q)
        report(name, L, q)
        if do_check:
            check(name, L)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("scenarios", nargs="+")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    main(a.scenarios, a.check)
