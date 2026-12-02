"""
Input of the feat pipeline: covariance + aligned ADP of every row (src/charting/feat/features.py), 2240
numbers per row: 256 of covariance (trace 1) and 16 beams x 124 taps of ADP (peak at tap 0, unit norm).
Both are second order quantities normalised per row, so the start time, phase and level of the
transmission do not enter.
"""
from src.charting.common.data import cached_matrix
from src.charting.feat import features as FT

D = FT.N_FEAT


def build(rec, scenario, cfg, rebuild=False):
    return cached_matrix(rec, scenario, "feat", D, lambda h, s, w: FT.features(h), rebuild)
