# UAV 3D source localization

Localization of an RF source from a drone, MUSIC and channel charting on the same data.

## Pipeline (the same for both methods)
1. `src/dataset`: scenes and ray tracing -> `data/datasets/<scenario>.npz`
2. `src/receiver`: receiver of the drone (preamble search, LS taps, detection, SNR, usable, covariance)
   -> `data/received/<scenario>_N1_P20.npz`. With N = 1 the source transmits at time zero and the whole signal
   is in the capture window (assumption); charting removes the absolute delay by aligning on the detected preamble.
3. `src/common/split.py`: one split of the sources (test 20%, validation 10%, train 70%)
4. `src/music`: MUSIC4 baseline (`python -m src.music.run <scenario> --set val|test`) -> `results/music/`
5. `src/charting`: channel charting, same received file, split and usable rule as MUSIC, two pipelines
   - `common/`: what both share. `data.py` received file, mask, split, LoS; `triplets.py` triplets from the true
     positions (local neighbours + distance bands 5, 10, 20, 40, 80 m); `blocks.py` sizes S, M, L and heads
     across the waypoints (mlp, tf, cnn, gru); `losses.py` triplet, consistency between waypoints;
     `calibrate.py` mini net on 5% known sources; `train.py` one run; `queue.py` an experiment file
     (resumable); `evaluate.py` tables against MUSIC4 (median, p90, RMSE, MAE, 2D, vertical), LoS groups, paired bootstrap;
     every run also stores the chart quality (TW, CT, KS against the true positions)
   - `csi/`: whole CSI. `input.py` taps aligned on the detected preamble, phase and level fixed;
     `models.py` row encoders mlp, linear, cnn (1D along the delay), array (3D over the 4 x 4 antennas and delay)
   - `feat/`: covariance + ADP. `features.py`, `input.py`; `models.py` two branches with fusion
   - one run: `python -m src.charting.common.train --pipeline csi --scenario urbancircle_d1 --name base_s0 [--set model.head=tf]`
   - an experiment: `python -m src.charting.common.queue experiments/csi/architectures.json`
   - table: `python -m src.charting.common.evaluate --scenarios urbancircle_d1 --runs csi/base_csi_s0 feat/base_feat_s0 [--groups]`
   - configs: `configs/csi.json`, `configs/feat.json`; experiments: `experiments/input.json`,
     `experiments/<csi|feat>/architectures.json`, `experiments/<csi|feat>/losses.json`; results in
     `results/charting/<scenario>/<pipeline>/<run>/`
6. `src/metrics`: errors and paired bootstrap, the same for both

Scenarios: `scenario1_circle` (plain), `scenario2_circle` (rural, one building), `urbancircle_d1` (city).
`data/` and `results/` are not in git.

Tests: `python -m pytest -q tests` (csi input invariant to the start time and phase of the transmission,
triplets, model shapes of both pipelines, a short training run of both). Notebooks: `notebooks/01_received.ipynb`, `notebooks/02_results.ipynb`.

## Setup
    python3.12 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
