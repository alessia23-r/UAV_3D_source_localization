"""
Scenarios of the thesis: a scenario is a scene (geometry, materials, sources) plus a drone trajectory, named
<scene>_<trajectory> (plain_circle, rural_lawn, ...). The list of scenes, trajectories and ray tracing settings is
configs/scenarios.json, the scenes are built by src/scene/build_<scene>.py and the layouts by src/scene/layout.py.
What a scenario fixes here: the scene folder, the layout file, the solver of the ray tracing and the audibility
threshold (ETA_DB of the receiver, the same for every scenario).
"""
from pathlib import Path

import numpy as np

from src.common.config import (CARRIER_FREQ, ARRAY_ROWS, ARRAY_COLS, ARRAY_SPACING,
                               ARRAY_PATTERN, ARRAY_POLARIZATION, TX_PATTERN, TX_POLARIZATION, ETA_DB)
from src.scene.layout import CONFIG, split, make as make_layout

ROOT = Path(__file__).resolve().parents[2]

# Beckmann roughness (only if a scene lists rough materials): rho = exp(-8 (pi sigma sin(psi) / lambda)^2),
# S = sqrt(1 - rho^2), so that the specular field is reduced by sqrt(1 - S^2) = rho. psi is the median grazing
# angle of the ground reflection in the plain scene.
PSI_REF_DEG = 25.5
ROUGHNESS_RMS_M = {"ground_material": 2e-3, "pavement_material": 0.5e-3, "buildings_material": 0.5e-3}
XPD = 0.0

SCENARIOS = {f"{s}_{t}": dict(scene=s, trajectory=t, solver=CONFIG["solvers"][c["solver"]],
                              roughness=c.get("roughness"), max_dist=c.get("max_dist"), eta_db=None)
             for s, c in CONFIG["scenes"].items() for t in CONFIG["trajectories"]}


def beckmann_s(sigma_h, psi_deg=PSI_REF_DEG, freq=CARRIER_FREQ):
    lam = 299792458.0 / freq
    rho = np.exp(-8.0 * (np.pi * sigma_h * np.sin(np.radians(psi_deg)) / lam) ** 2)
    return float(np.sqrt(1.0 - rho ** 2))


def scene_dir(name):
    return ROOT / "scenes" / split(name)[0]


def layout_path(name):
    """Layout file of the scenario, built (with its scene) if missing."""
    return make_layout(name)


def eta_db(name):
    """Audibility threshold [dB]: ETA_DB of the receiver (src/common/config.py, notebooks/01_threshold.ipynb)."""
    v = SCENARIOS[name]["eta_db"]
    return float(ETA_DB if v is None else v)


def build_scene(name):
    """Load the scene of a scenario with the drone array, the source antenna and its roughness."""
    import sionna.rt as rt
    cfg = SCENARIOS[name]
    make_layout(name)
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
