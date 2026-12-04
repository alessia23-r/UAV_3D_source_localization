"""
Synthetic urban scene (kept as a backup of the real urban scene): flat ground and a grid of concrete blocks.

Square area AREA x AREA m (120 m), NB x NB blocks (4 x 4) of side BLOCK (20 m) separated by streets STREET wide (10 m),
heights uniform in [H_BLD_MIN, H_BLD_MAX] = [6, 16] m (seed 11). Walls and roofs of every block, flat normals.
Flight area: the square. Sources: uniform in the streets, at least MARGIN (1 m) from every block and 0.5 m inside the
border (seed SOURCE_SEED), heights uniform in [H_MIN, H_MAX] (seed SOURCE_SEED + 1). The scene of the first version is
the urbansynth_circle dataset.

    python -m src.scene.build_urbansynth [--force]
"""
import argparse
from pathlib import Path

import numpy as np

from src.common.config import SOURCE_SEED, H_MIN, H_MAX
from src.scene.meshio import write_ply, write_xml, done

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "scenes" / "urbansynth"
AREA, NB, BLOCK, STREET, H_BLD_MIN, H_BLD_MAX, MARGIN = 120.0, 4, 20.0, 10.0, 6.0, 16.0, 1.0


def box(x0, y0, x1, y1, h):
    """Walls and roof of a box on z = 0, outward normals (no floor)."""
    V = np.array([[x0, y0, 0], [x1, y0, 0], [x1, y1, 0], [x0, y1, 0],
                  [x0, y0, h], [x1, y0, h], [x1, y1, h], [x0, y1, h]], float)
    F = np.array([[4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4], [2, 3, 7], [2, 7, 6],
                  [1, 2, 6], [1, 6, 5], [3, 0, 4], [3, 4, 7]])
    return V, F


def blocks():
    """(NB * NB, 5): x0, y0, x1, y1, height of every block."""
    off = (AREA - (NB * BLOCK + (NB - 1) * STREET)) / 2
    rng = np.random.default_rng(11)
    R = []
    for i in range(NB):
        for j in range(NB):
            x0, y0 = off + i * (BLOCK + STREET), off + j * (BLOCK + STREET)
            R.append((x0, y0, x0 + BLOCK, y0 + BLOCK, rng.uniform(H_BLD_MIN, H_BLD_MAX)))
    return np.array(R)


def build(force=False):
    if done(OUT, force):
        return OUT
    Vs, Fs = [], []
    for x0, y0, x1, y1, h in blocks():
        V, F = box(x0, y0, x1, y1, h)
        Fs.append(F + sum(len(v) for v in Vs))
        Vs.append(V)
    write_ply(OUT / "meshes" / "buildings_concrete.ply", np.vstack(Vs), np.vstack(Fs))
    G = np.array([[0, 0, 0], [AREA, 0, 0], [AREA, AREA, 0], [0, AREA, 0]], float)
    write_ply(OUT / "meshes" / "terrain_ground.ply", G, np.array([[0, 1, 2], [0, 2, 3]]))
    write_xml(OUT, [("buildings_concrete", "buildings_material", True), ("terrain_ground", "ground_material")],
              materials=["buildings_material", "ground_material"])
    n = int(AREA) + 1
    np.savez(OUT / "terrain_grid.npz", x0=0.0, y0=0.0, step=1.0, Z=np.zeros((n, n), np.float32))
    print(f"urbansynth -> {OUT}")
    return OUT


def area():
    return dict(o=np.zeros(2), u=np.array([1.0, 0.0]), v=np.array([0.0, 1.0]), Lu=AREA, Lv=AREA)


def footprint():
    """Ground footprint of the blocks, shapely geometry."""
    from shapely.geometry import box as rect
    from shapely.ops import unary_union
    return unary_union([rect(x0, y0, x1, y1) for x0, y0, x1, y1, _ in blocks()])


def sources(density):
    R = blocks()
    n = int(round(density * (AREA * AREA - NB * NB * (BLOCK + 2 * MARGIN) ** 2)))
    rng = np.random.default_rng(SOURCE_SEED)
    xy = []
    while len(xy) < n:
        c = rng.uniform(0.5, AREA - 0.5, 2)
        if not ((c[0] > R[:, 0] - MARGIN) & (c[0] < R[:, 2] + MARGIN) & (c[1] > R[:, 1] - MARGIN)
                & (c[1] < R[:, 3] + MARGIN)).any():
            xy.append(c)
    return np.array(xy), np.random.default_rng(SOURCE_SEED + 1).uniform(H_MIN, H_MAX, n)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    build(ap.parse_args().force)
