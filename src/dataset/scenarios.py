"""
The four scenarios in one place: which scene to load, which propagation effects
the solver traces, how rough the terrain is and how far a link may be.
scenario1 is the bare terrain, scenario2 the terrain with the DLR building;
the _s versions add diffuse scattering on the terrain.
"""
from pathlib import Path

import numpy as np

from src.common.config import (CARRIER_FREQ, MAX_DEPTH, ARRAY_ROWS, ARRAY_COLS, ARRAY_SPACING,
                               ARRAY_PATTERN, ARRAY_POLARIZATION, TX_PATTERN, TX_POLARIZATION, ETA_DB)

ROOT = Path(__file__).resolve().parents[2]

# Beckmann roughness: rho = exp(-8 (pi sigma sin(psi) / lambda)^2), S = sqrt(1 - rho^2),
# so that the specular field is reduced by sqrt(1 - S^2) = rho. psi is the median grazing
# angle of the ground reflection in scenario 1.
PSI_REF_DEG = 25.5
ROUGHNESS_RMS_M = {"ground_material": 2e-3, "pavement_material": 0.5e-3,
                   "buildings_material": 0.5e-3}          # building concrete: the same sigma as the pavement of scenario 1
XPD = 0.0


def beckmann_s(sigma_h, psi_deg=PSI_REF_DEG, freq=CARRIER_FREQ):
    lam = 299792458.0 / freq
    rho = np.exp(-8.0 * (np.pi * sigma_h * np.sin(np.radians(psi_deg)) / lam) ** 2)
    return float(np.sqrt(1.0 - rho ** 2))


_SOLVER_1 = dict(max_depth=MAX_DEPTH, los=True, specular_reflection=True,
                 diffuse_reflection=True, refraction=True)
_SOLVER_2 = dict(max_depth=MAX_DEPTH, los=True, specular_reflection=True,
                 diffuse_reflection=False, refraction=True, diffraction=True,
                 edge_diffraction=False, diffraction_lit_region=False)

SCENARIOS = {
    "scenario1": dict(scene="scenario1", solver=_SOLVER_1, roughness=None, max_dist=None, eta_db=-12.0),
    "scenario1_s": dict(scene="scenario1", solver=_SOLVER_1,
                        roughness=["ground_material", "pavement_material"], max_dist=None, eta_db=-9.0),
    "scenario2": dict(scene="scenario2", solver=_SOLVER_2, roughness=None, max_dist=None, eta_db=-12.0),
    "scenario2_s": dict(scene="scenario2", solver=dict(_SOLVER_2, diffuse_reflection=True),
                        roughness=["ground_material", "buildings_material"], max_dist=None, eta_db=None),
}

# circle trajectories (02/12): the scenes of scenario1 and scenario2, and the urban city scene
SCENARIOS["scenario1_circle"] = dict(SCENARIOS["scenario1"], eta_db=None)
SCENARIOS["scenario2_circle"] = dict(SCENARIOS["scenario2"], eta_db=None)
SCENARIOS["urbancircle_d1"] = dict(scene="urban_b20_s10_h6-16_circle_d1", solver=None, roughness=None,
                                   max_dist=None, eta_db=None)    # solver of the urban ray tracing: to add


def scene_dir(name):
    return ROOT / "scenes" / SCENARIOS[name]["scene"]


def eta_db(name):
    """Audibility threshold [dB]: ETA_DB of the receiver (src/common/config.py, notebooks/00_threshold.ipynb) unless
    the scenario sets its own (only the old scenarios of the first version do)."""
    v = SCENARIOS[name]["eta_db"]
    return float(ETA_DB if v is None else v)


def build_scene(name):
    """Load the scene of a scenario with the drone array, the source antenna and its roughness."""
    import sionna.rt as rt
    cfg = SCENARIOS[name]
    scene = rt.load_scene(str(scene_dir(name) / "scene.xml"), merge_shapes=True)
    scene.frequency = CARRIER_FREQ
    scene.tx_array = rt.PlanarArray(num_rows=1, num_cols=1, pattern=TX_PATTERN,
                                    polarization=TX_POLARIZATION)
    scene.rx_array = rt.PlanarArray(num_rows=ARRAY_ROWS, num_cols=ARRAY_COLS,
                                    vertical_spacing=ARRAY_SPACING, horizontal_spacing=ARRAY_SPACING,
                                    pattern=ARRAY_PATTERN, polarization=ARRAY_POLARIZATION)
    for mat in cfg["roughness"] or []:
        s = beckmann_s(ROUGHNESS_RMS_M[mat])
        m = scene.radio_materials[mat]
        m.scattering_coefficient = s
        m.xpd_coefficient = XPD
        assert abs(float(m.scattering_coefficient[0]) - s) < 1e-5, f"{mat}: S not applied"
    return scene