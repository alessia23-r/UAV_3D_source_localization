# UAV 3D source localization

Localization of an RF source from a drone, MUSIC and channel charting on the same data.

## Pipeline (the same for both methods)
1. `src/dataset`: scenes and ray tracing -> `data/datasets/<scenario>.npz`
2. `src/receiver`: receiver of the drone (new transmission per link: random start time and phase,
   preamble search, LS taps, detection, SNR, usable, covariance) -> `data/received/<scenario>_N1_P20.npz`
3. `src/common/split.py`: one split of the sources (test 20%, validation 10%, train 70%)
4. `src/music`: MUSIC4 baseline (`python -m src.music.run <scenario>`) -> `results/music/`
5. `src/charting`: channel charting, same received file, split and usable rule as MUSIC
   - `data.py` input matrices (whole CSI aligned on the detected preamble, or covariance + ADP)
   - `triplets.py` triplets from the true positions (bands 5, 10, 20, 40, 80 m), `models.py` row encoders and heads
     (mlp, cnn, array, linear x mlp, cnn, tf, gru; sizes S, M, L), `losses.py`, `calibrate.py` (mini net on 5%)
   - `train.py` one run: `python -m src.charting.train --scenario urbancircle_d1 --name base_s0 [--set model.head=tf]`
   - `queue.py` an experiment file, resumable: `python -m src.charting.queue experiments/input.json`
   - `configs/charting.json` default config; `experiments/`: `input.json`, `architectures.json`, `losses.json`
   - `evaluate.py` tables against MUSIC4, LoS groups, paired bootstrap
6. `src/metrics`: errors and paired bootstrap, the same for both

Scenarios: `scenario1_circle` (plain), `scenario2_circle` (rural, one building), `urbancircle_d1` (city).
`data/` and `results/` are not in git.

Tests: `python -m pytest -q tests` (input invariance to start time, phase and level of the transmission,
triplets, model shapes, a short training run). Notebooks: `notebooks/01_received.ipynb`, `notebooks/02_results.ipynb`.

## Setup
    python3.12 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
