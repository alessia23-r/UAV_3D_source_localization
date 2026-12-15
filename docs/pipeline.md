# Pipeline

The same data feed both methods. MUSIC4 and channel charting read the same received file, the same split of the
sources and the same rule for which links are usable, so every difference in the results comes from the method.

## 1. Scene and layout

`src/scene/build_<scene>.py` turns the raw files in `data/raw/` into a Sionna scene in `scenes/<scene>/` (meshes,
`scene.xml`, a terrain grid). `src/scene/layout.py` places the sources and the drone waypoints of a trajectory and
writes `scenes/<scene>/layouts/<trajectory>.npz`. The sources belong to the scene, so every trajectory of a scene sees
the same sources. Scenes, sources and layouts are in git. See [scenarios.md](scenarios.md).

## 2. Ray tracing

`src/dataset/generate.py` traces every pair of source and waypoint with Sionna RT and stores the clean IQ of the link:
the channel taps convolved with the Zadoff-Chu preamble, without transmit power and without noise. Pairs are written
in shards of 1000, so a run that stops goes on from the last shard.

    python -m src.dataset.generate plain_lawn                                         one process
    python -m src.dataset.generate urbandlr_lawn --part 3 --parts 10 --max-new 30000  one block of several
    python -m src.dataset.generate urbandlr_lawn --collect                            after all the blocks

With several blocks the IQ stays in the shards (`data/datasets/<scenario>_shards/`) and `--collect` writes only the
metadata. `--max-new` makes a process stop after that many new pairs: the memory that Sionna keeps growing is given
back, and a loop starts the process again (see [cara.md](cara.md)).

## 3. Receiver

`src/receiver/make_received.py` passes every link through the receiver of the drone once, with a fixed seed: transmit
power and thermal noise, least squares taps, search of the preamble, detection, SNR and spatial covariance. A link is
usable when it is detected and its estimated SNR is above eta = -12 dB (`notebooks/01_threshold.ipynb`). Only
quantities the drone could measure are used.

    python -m src.receiver.make_received plain_lawn --workers 8 [--p-tx 10]

Output: `data/received/<scenario>_N1_P20.npz`, plus `_h_hat.npy` and `_R.npy` for the large arrays. The noise of a link
comes from its own generator (seed, source, waypoint), so it is the same at every transmit power and with any number of
processes.

## 4. Split

`src/common/split.py`: test 20% of the sources, validation 10%, training 70%, by source. All the links of a source are
always in the same group. The test sources are used only at the very end ([tuning.md](tuning.md), final models).

## 5. MUSIC4

`python -m src.music.run <scenario> --set val|test [--waypoints half]`, output in `results/music/`. See
[music.md](music.md).

## 6. Channel charting

The input matrices are written once in `data/inputs/` and read memory mapped. A network is trained on them, then a
small calibration network maps the chart to metres. See [charting.md](charting.md) and [tuning.md](tuning.md).

## 7. Metrics

`src/metrics/metrics.py`, the same for both methods: per source the 3D, horizontal and vertical errors; over the
sources median, p90, p95, RMSE and MAE. Medians come with a 95% bootstrap interval, and two methods on the same
sources are compared with a paired bootstrap of the difference of their medians. A difference counts as significant
when its interval does not contain 0.

## The one script

`slurm/receiver.sh <scenario>` does steps 3 to 5 in a row and, if the scenario is in `experiments/tuning.json`, writes
the input files of the tuning. It works the same with `bash` on the spark and with `sbatch` on CARA, and skips what
is already done; MUSIC4 needs Sionna, which cannot be imported on the processor nodes of CARA, so that step runs on the
spark ([music.md](music.md)).

## Notebooks

Each notebook is written by its generator in `notebooks/make/` (`python notebooks/make/make_03_music.py`): edit the
generator, never the notebook. In order: `00_scenes`, `01_threshold`, `02_received`, `03_music`, `04_tuning`, `05_validation`, `06_trajectories` (every model on every flight and on the ablation of the number of
waypoints, val sources, before the choice), `07_complexity`, `08_results`, `09_chart_maps`, `10_knn` (kNN fingerprinting, the classical reference
without a network: `src/charting/common/knn.py`, `slurm/knn.sh <scene>` then `--test`), `11_power` (for now only the
title: the definitive study of the transmit power; the trial is `preliminary/preliminary_power`). The figures and
tables go to `results/report/` or `results/scenes/`.
