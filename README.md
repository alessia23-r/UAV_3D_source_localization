# UAV 3D source localization

Localization of an RF source from a drone, MUSIC and channel charting on the same data.

## Pipeline (the same for both methods)
1. `src/dataset`: scenes and ray tracing -> `data/datasets/<scenario>.npz`
2. `src/receiver`: receiver of the drone (new transmission per link: random start time and phase,
   preamble search, LS taps, detection, SNR, usable, covariance) -> `data/received/<scenario>_N1_P20.npz`
3. `src/common/split.py`: one split of the sources (test 20%, validation 10%, train 70%)
4. `src/music`: MUSIC4 baseline (`python -m src.music.run <scenario>`) -> `results/music/`
5. `src/charting`: channel charting (being rewritten)
6. `src/metrics`: errors and paired bootstrap, the same for both

Scenarios: `scenario1_circle` (plain), `scenario2_circle` (rural, one building), `urbancircle_d1` (city).
`data/` and `results/` are not in git.

## Setup
    python3.12 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
