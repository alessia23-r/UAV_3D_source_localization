"""
Ground height lookup from a scenario terrain grid (terrain_grid.npz: x0, y0,
step, Z on a regular grid in the scene frame). Layout heights are above the
ground, so the absolute z of a point is ground_z(x, y) plus its height.
"""
import numpy as np


class Terrain:
    def __init__(self, grid_path):
        g = np.load(grid_path)
        self.x0, self.y0, self.step = float(g["x0"]), float(g["y0"]), float(g["step"])
        self.Z = np.asarray(g["Z"])
        self.ny, self.nx = self.Z.shape

    def ground_z(self, x, y):
        """Height of the nearest grid cell, scene frame."""
        i = min(max(int(round((x - self.x0) / self.step)), 0), self.nx - 1)
        j = min(max(int(round((y - self.y0) / self.step)), 0), self.ny - 1)
        return float(self.Z[j, i])