# UAV 3D source localization

Localization of an RF source from a drone, MUSIC and channel charting on the same data.

Everything is rebuilt from the raw data with the scripts in `slurm/` (section Cluster below, order of the steps in
docs/tuning.md); every step is skipped when its output is already there.

## Scenarios
A scenario is a scene plus a drone trajectory, `<scene>_<trajectory>` (e.g. `plain_circle`, `rural_lawn`), listed
in `configs/scenarios.json`. Every scene has one set of sources shared by all its trajectories.
- scenes (`src/scene/build_<scene>.py` -> `scenes/<scene>/`: meshes, `scene.xml`, terrain grid):
  - `plain`: real terrain, 100 x 100 m window of the DLR site, no buildings. Raw: `dgm1_669_5328.tif` (DGM1, 1 m
    terrain model of the Bavarian survey, tile 669/5328, UTM32N) and `atkis_clipped.gpkg` (ATKIS roads and squares).
  - `rural`: the DLR building and its terrain. Raw: `dlr_site_v4.obj` (Fusion export delivered by DLR, cm).
  - `urbandlr`: the DLR campus, 12 buildings and a tower on the real terrain, about 308 x 286 m. Raw: `DLR_Geom_3.stl` (DLR, mm);
    concrete buildings, 110 glass windows on 4 buildings.
  The raw files go in `data/raw/` (not in git: the OBJ is 728 MB).
- trajectories (`src/scene/trajectory.py`): `lawn` (serpentine at 20 m, 20 x 20 m grid in every scene), `lawn100`
  (100 m, over the grid nodes of `lawn20x20` of `lawn` with the same named subsets: the two differ only in height) and `circle` (20 m, radius 1/3
  of the area, a waypoint every 10 m of arc), only for the preliminary screening, whose data are in `old/preliminary/`
  (`notebooks/preliminary/` reads them there). Subsets without new ray tracing (`src/common/waypoints.py`): `lawn<L>x<S>` and the named subsets of the
  layout (`configs/scenarios.json`). The synthetic city of the first datasets (`urbansynth`) is in `old/`.
- `src/scene/layout.py`: sources of the scene and waypoints -> `scenes/<scene>/layouts/<trajectory>.npz`.
Check against the first version of the thesis: `plain` is identical file by file; in `rural` the
terrain, the windows, the terrain grid, the sources and the waypoints are identical, the building has the same surface
but another triangulation of its flat walls (551 k instead of 760 k triangles: the old scene was built with a version
of the builder that was never committed); the circle layouts are identical (tests/test_scene.py against
tests/reference/).

## Pipeline (the same for both methods)
1. `src/scene` (above) and `src/dataset`: ray tracing -> `data/datasets/<scenario>.npz`
Audibility threshold of the receiver: eta = -12 dB (`ETA_DB`, `notebooks/01_threshold.ipynb`, Algorithm 1 on one link of
`plain_circle`), the same for every scenario.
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
     (resumable); `evaluate.py` tables against MUSIC4 (median, p90, p95, RMSE, MAE, 2D, vertical), LoS groups, paired bootstrap;
     every run also stores the chart quality (TW, CT, KS against the true positions)
   - `csi/`: whole CSI. `input.py` taps aligned on the detected preamble, phase and level fixed;
     `models.py` row encoders mlp, linear, cnn (1D along the delay), array (3D over the 4 x 4 antennas and delay)
   - `feat/`: covariance + ADP. `features.py`, `input.py`; `models.py` two branches with fusion
   - one run: `python -m src.charting.common.train --pipeline csi --scenario rural_circle --name base_s0 [--set model.head=tf]`
   - an experiment file (a list of runs, each a few changes to the default config):
     `python -m src.charting.common.queue <file>.json`
   - table: `python -m src.charting.common.evaluate --scenarios rural_circle --runs csi/base_csi_s0 feat/base_feat_s0 [--groups]`
   - configs: `configs/csi.json`, `configs/feat.json`; experiments: `experiments/tuning.json` (the tuning) and
     `experiments/calibration.json` (the calibration network); the experiment files of the screening before the tuning
     are in `old/experiments/` (not in git); results in
     `results/charting/<scenario>/<pipeline>/<run>/`
6. `src/metrics`: errors and paired bootstrap, the same for both

`data/`, `scenes/` and `results/` are not in git.

Tests: `python -m pytest -q tests` (layouts of the circle datasets rebuilt exactly, csi input invariant to the start time and phase of the transmission,
triplets, model shapes of both pipelines, a short training run of both). Notebooks: `00_scenes` (scenes and layouts, top views and 3D), `01_threshold` (audibility threshold of the receiver,
Algorithm 1), `02_received` (usable links, lag, SNR), `03_music` (MUSIC4 alone on every scene and flight: localized sources, errors, why a source is not localized), `04_tuning` (studies of the hyperparameter tuning, also while they run), `05_validation` (calibration network, cross validation, which models are really better), `06_trajectories` (every model on every flight and on the ablation of the number of waypoints, val sources, before the choice), `07_complexity` (error against parameters and operations), `08_results` (final results on the test sources, every trajectory, against MUSIC4), `09_chart_maps` (charts and error maps of the final models), `10_knn` (kNN fingerprinting), `11_power` (transmit power); in `notebooks/preliminary/` the screening before Optuna: `preliminary_chart_maps` (charts and error maps), `preliminary_results`
(MUSIC4 and charting results, half circle) and `preliminary_models` (architectures, quality against cost). Every
notebook is written by its generator in `notebooks/make/`.

## Cluster
On CARA (SLURM) the long jobs are in `slurm/`, to launch from the repo root; the same command again goes on after a stop:
    sbatch --array=0-4 slurm/raytracing.sh rural_lawn      # 5 nodes with 4 GPUs
    sbatch slurm/receiver.sh rural_lawn                    # links, receiver, MUSIC4, inputs of the tuning (MUSIC4 on the spark: docs/music.md)
    bash slurm/chain.sh 10 slurm/tuning.sh all             # the 24 studies (csi and feat, 4 heads, 3 scenes), jobs of 1 day in chains
    bash slurm/chain.sh 3 slurm/validation.sh rural_lawn feat gru  # best trial of a study: calibration network, cross validation
    bash slurm/chain.sh 3 slurm/final.sh rural --all-models --val  # every model on every flight and on the ablation, val sources
    bash slurm/chain.sh 3 slurm/complexity.sh rural_lawn   # the same networks at other widths, and their profile
    python -m src.charting.common.choice                   # proposes one architecture for all the scenes (cross validation, all the metrics)
    python -m src.charting.common.choice --approve feat_gru        # approves it (or another one)
    sbatch slurm/tuning.sh rural_lawn supervised           # supervised reference on that architecture (true positions, no triplets)
    sbatch slurm/validation.sh rural_lawn supervised       # its cross validation
    bash slurm/chain.sh 3 slurm/final.sh rural --all-models        # every model on every flight, test sources (can run before the choice)
    bash slurm/chain.sh 3 slurm/final.sh rural --supervised        # the supervised reference on every flight, after the choice
    sbatch slurm/knn.sh rural                              # kNN (k = 5) and centroid, val sources; --test after the final models
Details in docs/ (docs/tuning.md for the order of the steps, docs/cara.md for the cluster).

## Setup
    python3.12 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
