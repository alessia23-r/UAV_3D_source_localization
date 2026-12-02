"""
Parameters shared by every part of the pipeline: signal, arrays, antennas,
receiver noise and capture window. Scenario specific settings (scene, solver,
roughness) live in src/dataset/scenarios.py.
"""
import numpy as np

# signal
C0 = 299792458.0
CARRIER_FREQ = 28e9                  # Hz
BANDWIDTH = 200e6                    # Hz, equal to the sample rate (one sample per symbol)
SAMPLE_RATE = BANDWIDTH
LAMBDA = C0 / CARRIER_FREQ           # about 10.7 mm
ZC_LENGTH = 139                      # Zadoff-Chu preamble length (prime)
ZC_ROOT = 1

# capture window: 256 IQ samples, taps from lag -6 to the last lag where the whole preamble fits
IQ_LEN = 256
L_MIN = -6
L_GUARD = 6
L_MAX_WINDOW = IQ_LEN - ZC_LENGTH    # 117

# drone receiver: horizontal 4x4 array of short dipoles, half wavelength spacing, looking down
ARRAY_ROWS, ARRAY_COLS = 4, 4
N_ANT = ARRAY_ROWS * ARRAY_COLS
ARRAY_SPACING = 0.5                  # in wavelengths
ARRAY_PATTERN = "dipole"
ARRAY_POLARIZATION = "V"
RX_ORIENTATION = [0.0, float(np.pi / 2), 0.0]

# sources: one short dipole with a horizontal axis, co-polarized with the drone array
TX_PATTERN = "dipole"
TX_POLARIZATION = "V"
TX_ORIENTATION = [0.0, float(np.pi / 2), 0.0]
N_SOURCES = 1000
SOURCE_SEED = 42
H_MIN, H_MAX = 0.2, 10.0             # source height above ground [m]

# flight: planar, at this height above the ground under the first waypoint
DRONE_ALTITUDE = 20.0                # m

# transmit power and receiver noise (thermal only, kTBF)
P_TX_DBM = 20.0
BOLTZMANN = 1.380649e-23
NOISE_TEMPERATURE_K = 290.0
NOISE_FIGURE_DB = 6.0
NOISE_FLOOR_W = BOLTZMANN * NOISE_TEMPERATURE_K * BANDWIDTH * 10 ** (NOISE_FIGURE_DB / 10)


def noise_floor_w(nf_db=NOISE_FIGURE_DB):
    """Thermal noise power per sample kTBF [W] for a receiver noise figure nf_db."""
    return BOLTZMANN * NOISE_TEMPERATURE_K * BANDWIDTH * 10 ** (nf_db / 10)

# ray tracing
MAX_DEPTH = 5
MAX_PATHS = 5                        # per path metadata saved for the strongest paths only
# audibility threshold eta: a property of the receiver (array, preamble, noise), computed once with Algorithm 1 on
# scenario1_circle (terrain only, the cleanest channel; notebooks/00_threshold.ipynb) and used for every scenario,
# so that it does not depend on the environment nor on the trajectory
ETA_DB = -12.0

# split of the sources (system model, section 9): 20% test, then 10% of all sources for validation
SPLIT_SEED, TEST_FRAC = 0, 0.20
VAL_SEED, VAL_FRAC = 7, 0.10

# preamble detection: false alarm probability per window, as the 3GPP PRACH requirement (0.1%)
PFA = 1e-3
