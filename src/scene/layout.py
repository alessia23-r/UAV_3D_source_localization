"""
Layout of a scenario (scene + trajectory, configs/scenarios.json): the sources of the scene (drawn once, shared by
all its trajectories) and the waypoints of the trajectory, in the frame of the scene, z above the ground.

    scenes/<scene>/sources.npz            xy (n, 2), heights (n,), density
    scenes/<scene>/layouts/<traj>.npz     sources (n, 3: x, y, height above ground), heights, waypoints (W, 3: x, y,
                                          height above the ground under the first waypoint), the format read by
                                          src/dataset/generate.py
Waypoints over no ground are dropped when the scene has an irregular outline (builder.outline(), urbandlr):
the drone flies only over the delivered terrain. Every file is written once and loaded afterwards (--force to rebuild).
The scene itself is built first if missing.

    python -m src.scene.layout plain_circle [--force]
"""
import argparse
import importlib
import json
from pathlib import Path

import numpy as np

from src.scene.trajectory import waypoints

ROOT = Path(__file__).resolve().parents[2]
CONFIG = json.loads((ROOT / "configs" / "scenarios.json").read_text())


def split(name):
    """'plain_circle' -> ('plain', 'circle')."""
    scene, _, traj = name.partition("_")
    if scene not in CONFIG["scenes"] or traj not in CONFIG["trajectories"]:
        raise ValueError(f"{name}: unknown scene or trajectory (configs/scenarios.json)")
    return scene, traj


def builder(scene):
    return importlib.import_module(f"src.scene.{CONFIG['scenes'][scene]['builder']}")


def scene_sources(scene, force=False):
    f = ROOT / "scenes" / scene / "sources.npz"
    dens = CONFIG["scenes"][scene]["density"]
    if f.exists() and not force:
        z = np.load(f)
        if float(z["density"]) == dens:
            return z["xy"], z["heights"]
    xy, h = builder(scene).sources(dens)
    np.savez(f, xy=xy, heights=h, density=dens)
    print(f"{scene}: {len(xy)} sources ({dens:g} per m2) -> {f}")
    return xy, h


def make(name, force=False):
    scene, traj = split(name)
    f = ROOT / "scenes" / scene / "layouts" / f"{traj}.npz"
    if f.exists() and not force:
        return f
    B = builder(scene)
    B.build()
    xy, h = scene_sources(scene, force)
    p = dict(CONFIG["trajectories"][traj])
    W = waypoints(B.area(), p.pop("kind"), **p)
    if hasattr(B, "outline"):                                 # irregular terrain: only waypoints over the ground
        from shapely.geometry import Point
        from shapely.prepared import prep
        ground = prep(B.outline())
        keep = [ground.contains(Point(x, y)) for x, y in W[:, :2]]
        if not all(keep):
            print(f"{name}: {len(W) - sum(keep)} of {len(W)} waypoints over no ground dropped")
        W = W[keep]
    f.parent.mkdir(parents=True, exist_ok=True)
    np.savez(f, sources=np.c_[xy, h], heights=h, waypoints=W)
    print(f"{name}: {len(xy)} sources, {len(W)} waypoints at {W[0, 2]:g} m -> {f}")
    return f


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("scenario")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    make(a.scenario, a.force)
