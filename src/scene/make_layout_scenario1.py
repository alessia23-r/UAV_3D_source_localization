"""
Layout of scenario 1: sources and drone waypoints in the scene frame, with z
measured above the ground, in the same format as scenes/scenario2/layout.npz.
It rebuilds the draw of the old v3h10 dataset: crop window and lawnmower come
from trajectory_v3.npz (tile frame), the source x and y are uniform in the
window, drawn in batches of 300 with seed 42, and the heights are uniform in
[H_MIN, H_MAX] with seed 43.

Run from the repo root: python -m src.scene.make_layout_scenario1
Output: scenes/scenario1/layout.npz
"""
from pathlib import Path

import numpy as np

from src.common.config import N_SOURCES, SOURCE_SEED, H_MIN, H_MAX

ROOT = Path(__file__).resolve().parents[2]
SCENE_DIR = ROOT / "scenes" / "scenario1"

# offset from the tile frame to the scene frame (south west corner of the 500 m DGM tile)
TILE_X_MIN = 669343.0 - 667995.01
TILE_Y_MIN = 5328020.0 - 5327978.57
BATCH = 300                          # candidates per draw, as in the old generator


def main():
    t = np.load(SCENE_DIR / "trajectory_v3.npz")
    wp = np.asarray(t["waypoints"], float)
    box_x, box_y = np.asarray(t["box_x"], float), np.asarray(t["box_y"], float)
    x0, y0 = box_x[0], box_y[0]
    w, h = box_x[1] - box_x[0], box_y[1] - box_y[0]

    # same calls in the same order as the old source_grid, so the random stream is identical
    rng = np.random.default_rng(SOURCE_SEED)
    xy = []
    while len(xy) < N_SOURCES:
        cx = rng.uniform(x0, x0 + w, BATCH)
        cy = rng.uniform(y0, y0 + h, BATCH)
        xy.extend(zip(cx, cy))
    xy = np.array(xy[:N_SOURCES])
    heights = np.random.default_rng(SOURCE_SEED + 1).uniform(H_MIN, H_MAX, N_SOURCES)

    shift = np.array([TILE_X_MIN, TILE_Y_MIN])
    sources = np.c_[xy + shift, heights]
    waypoints = np.c_[wp[:, :2] + shift, wp[:, 2]]
    np.savez(SCENE_DIR / "layout.npz", sources=sources, heights=heights, waypoints=waypoints)
    print(f"scenario1 layout: {len(sources)} sources, {len(waypoints)} waypoints "
          f"at {waypoints[0, 2]:g} m -> {SCENE_DIR / 'layout.npz'}")


if __name__ == "__main__":
    main()