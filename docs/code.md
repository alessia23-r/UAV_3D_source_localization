# Code map

What every module does, folder by folder. The docstring at the top of each file says which part of the system model
it implements and how to run it.

## `src/scene`

| File | Does |
|---|---|
| `build_plain.py`, `build_rural.py`, `build_urbandlr.py` | turn the raw files of a scene into meshes, `scene.xml` and a terrain grid in `scenes/<scene>/` |
| `layout.py` | sources of the scene and waypoints of a flight, with the named subsets, in `scenes/<scene>/layouts/<trajectory>.npz` |
| `trajectory.py` | the flights: serpentine, circle, the detours around tall buildings |
| `nlos.py` | line of sight of every link with a straight ray, before the ray tracing |
| `contour.py` | outlines of the terrain, the buildings and the paved areas, for the figures |
| `meshio.py` | PLY read and write, the Mitsuba XML with the radio materials at 28 GHz, the terrain grid |

## `src/dataset`

| File | Does |
|---|---|
| `generate.py` | ray tracing of every pair of source and waypoint with Sionna RT, in blocks and shards, `--collect` at the end |
| `channel.py` | the clean IQ of a link: taps convolved with the preamble |
| `merge_paths.py` | merges the paths that Sionna returns twice |
| `terrain.py`, `scenarios.py` | height of the terrain under a point, the scenarios of `configs/scenarios.json` |

## `src/receiver`

| File | Does |
|---|---|
| `receiver.py` | the receiver of one link: power, noise, least squares taps, search of the preamble, detection, SNR, covariance |
| `make_received.py` | every link of a scenario through the receiver, with a fixed seed per link, at a given transmit power |

## `src/music`

| File | Does |
|---|---|
| `music.py` | direction of arrival with MUSIC at one waypoint, coarse grid then refinement |
| `steering.py` | steering vectors of the array of the ray tracer (needs Sionna) |
| `triangulate.py` | least squares point closest to the lines of the 4 strongest waypoints |
| `run.py` | MUSIC4 on the val or test sources of a scenario, on every waypoint or a subset |

## `src/charting`

`common/` is shared by both inputs; `csi/` and `feat/` hold what differs.

| File | Does |
|---|---|
| `common/data.py` | received file, usable mask, split, cached input matrices |
| `common/triplets.py` | triplets from the true positions of the train sources: local neighbours and distance bands of 5, 10, 20, 40 and 80 m |
| `common/blocks.py` | sizes and the heads across the waypoints (`mlp`, `gru`, `lstm`, `tf`), the encoder applied only to the usable rows |
| `common/losses.py` | triplet loss, consistency between waypoints |
| `common/train.py` | one run: standardisation, training (with saves to resume), chart, evaluation |
| `common/calibrate.py` | the calibration network on the known sources (5% of the train sources, 3 draws) |
| `common/calib_tuning.py` | grid search of the calibration network, cross validation on the known sources |
| `common/supervised.py` | the supervised reference: the same network learning the true positions |
| `common/tuning.py` | the Optuna studies: search space, Sobol then TPE, pruning, several workers, restart |
| `common/crossval.py` | cross validation of a model with 8 folds over train and validation |
| `common/choice.py` | tables and proposal of the architecture, written only with `--approve` |
| `common/final.py` | every model or the chosen one on every flight, on the val sources (`--val`) or on the test sources |
| `common/scaling.py`, `common/complexity.py` | the same network at other widths; parameters, operations, inference time, profiler |
| `common/knn.py` | kNN fingerprinting (k = 5) and the centroid |
| `common/power.py` | the study on sources at other transmit powers |
| `common/report.py`, `common/evaluate.py` | what the notebooks read; tables against MUSIC4 |
| `csi/input.py`, `csi/models.py` | the whole CSI aligned on the detected preamble; row encoders (cnn along the delay, array over the 4 x 4 antennas) |
| `feat/features.py`, `feat/input.py`, `feat/models.py` | covariance and angle delay profile; two branches with fusion |

## `src/metrics` and `src/common`

| File | Does |
|---|---|
| `metrics/metrics.py` | 3D, horizontal and vertical errors, median, p90, p95, RMSE, MAE, bootstrap and paired bootstrap, chart quality |
| `metrics/groups.py` | groups of sources for the study of the blocked links, the same for MUSIC4 and charting |
| `common/config.py` | constants of the system: carrier, bandwidth, array, power, noise |
| `common/physics.py` | link quantities from the discrete time channel (gain and the others) |
| `common/split.py` | the split of the sources: 70% train, 10% validation, 20% test |
| `common/waypoints.py` | the subsets of a flight: `lawn<L>x<S>`, `first<k>`, `thin<k>`, the named ones |
