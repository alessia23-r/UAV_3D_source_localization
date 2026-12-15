# UAV 3D source localization: channel charting and MUSIC from a drone

A drone flies over an area and listens. Somewhere on the ground a radio source transmits a short preamble, and the
drone has to say where the source is, in 3D. This repository compares two ways of doing it on exactly the same data:

- **MUSIC4**, the model based baseline. At every waypoint the drone estimates the direction of arrival with MUSIC, and
  the source is the point closest to the lines of the 4 strongest waypoints.
- **Channel charting**, the learned approach. A neural network reads what the drone measured along the whole flight
  and places the source in a chart; a small calibration network maps the chart to metres using the positions of only
  5% of the training sources.

Everything comes from ray tracing with Sionna RT on three scenes of the DLR site in Oberpfaffenhofen: a bare terrain,
one building, and the whole campus with twelve buildings and a tower. Both methods read the same received file, the
same split of the sources and the same rule for which links are usable, so every difference in the results comes from
the method and not from the data.

This is the code of a Master's thesis at Politecnico di Milano, carried out at the German Aerospace Center (DLR),
institute KN, department SAN. The physics and the notation follow the system model of the thesis.

## Contents

1. [The setting](#the-setting)
2. [Scenes and flights](#scenes-and-flights)
3. [Pipeline](#pipeline)
4. [The two methods](#the-two-methods)
5. [How the models are chosen and evaluated](#how-the-models-are-chosen-and-evaluated)
6. [Results so far](#results-so-far)
7. [Getting started](#getting-started)
8. [Running everything](#running-everything)
9. [Notebooks](#notebooks)
10. [Repository layout](#repository-layout)
11. [Documentation](#documentation)
12. [Tests](#tests)

## The setting

| | |
|---|---|
| Carrier | 28 GHz, wavelength about 10.7 mm |
| Bandwidth | 200 MHz, one sample per symbol |
| Signal | Zadoff-Chu preamble of the 5G NR short PRACH, length 139, root 1 (0.70 µs) |
| Transmit power | 20 dBm (other powers in the power study) |
| Receiver | horizontal 4 x 4 array of dipoles at half a wavelength, under the drone |
| Noise | thermal, noise figure 6 dB |
| Usable link | preamble detected and estimated SNR above eta = -12 dB (`notebooks/01_threshold`) |
| Sources | one active source per measurement, standing still, on the ground at a height drawn per source |

The roles are the reverse of the usual channel charting setting: here the receiver moves and the sources stand still.
The natural application is monitoring the uplink of phones from a drone.

## Scenes and flights

A scenario is a scene plus a flight, `<scene>_<trajectory>`, for example `rural_lawn` or `urbandlr_lawn100`. Every
scene has one set of sources, shared by all its flights, spread with a density of one source per square metre of free
terrain (never inside a building).

| Scene | What it is | Sources |
|---|---|---|
| `plain` | 100 x 100 m of real terrain of the DLR site (DGM1 tile 669/5328 and ATKIS roads), no buildings | 10000 |
| `rural` | the DLR building on its terrain (Fusion export from DLR) | 13898 |
| `urbandlr` | the DLR campus, about 308 x 286 m: 12 buildings and a tower, 110 glass windows on 4 buildings | 55229 |

The drone flies a serpentine (`lawn`): lines along y 20 m apart, a waypoint every 20 m, at 20 m above the ground. In
`urbandlr` it goes around the buildings that are too tall, which adds a few waypoints off the grid. `lawn100` flies over
the same grid nodes at 100 m, so the two flights differ only in height.

| Scene | Serpentine `lawn20x20` | `lawn40x40` | Named subsets |
|---|---|---|---|
| `plain` | 36 waypoints | 9 | `half`, `square`, `corners` |
| `rural` | 60 | 15 | `street`, `lshape`, `half`, `square`, `corners` |
| `urbandlr` | 190 | 53 | `street`, `cross`, `around6`, `half`, `perimeter`, `square`, `corners` |

A subset switches waypoints off and needs no new ray tracing. Besides the named ones there is an ablation on the
number of waypoints at 20 m, `thin<k>`: the 20 m grid halved again and again (a checkerboard, then every other node,
then a checkerboard of those...), each level inside the one before and the waypoints spread evenly, down to the 4
corners. In `plain` that gives 36, 18, 9, 5 and 4 waypoints; in `rural` 60, 30, 15, 8, 6 and 4; in `urbandlr` 190, 93,
48, 25, 14, 6 and 4. Details in [docs/scenarios.md](docs/scenarios.md).

## Pipeline

```
raw data ──> scene and layout ──> ray tracing ──> receiver ──> split ──┬──> MUSIC4
             src/scene            src/dataset     src/receiver  src/common    src/music
                                                                       └──> channel charting ──> metrics
                                                                            src/charting           src/metrics
```

1. **Scene and layout** (`src/scene`). The raw files become a Sionna scene in `scenes/<scene>/` (meshes, `scene.xml`,
   terrain grid). `layout.py` places the sources and the waypoints of a flight in `scenes/<scene>/layouts/<trajectory>.npz`.
2. **Ray tracing** (`src/dataset/generate.py`). Every pair of source and waypoint is traced, and the clean IQ of the
   link is stored: the channel taps convolved with the preamble, without power and without noise. The work goes in
   blocks of sources, one process per GPU, and a process restarts after 30000 new pairs to give back the memory that
   Sionna keeps growing.
3. **Receiver** (`src/receiver`). Every link goes once through the receiver of the drone, with a fixed seed: transmit
   power and noise, least squares taps, search of the preamble, detection, estimated SNR, spatial covariance. Only
   quantities the drone could measure are used. Output `data/received/<scenario>_N1_P20.npz`.
4. **Split** (`src/common/split.py`). By source: 70% train, 10% validation, 20% test. All the links of a source stay in
   the same group, and the test sources are used only once, at the very end.
5. **MUSIC4** (`src/music`) on the validation and test sources, on every flight and subset, in `results/music/`.
6. **Channel charting** (`src/charting`): tuning, validation, every model on every flight, complexity, final models.
7. **Metrics** (`src/metrics`), the same for both methods: 3D, horizontal and vertical error per source; median,
   p90, p95, RMSE and MAE over the sources; 95% bootstrap intervals and paired bootstrap comparisons.

The whole chain is described step by step, with the files each step reads and writes, in
[docs/pipeline.md](docs/pipeline.md).

## The two methods

**MUSIC4** ([docs/music.md](docs/music.md)). With one source, the largest eigenvector of the 16 x 16 covariance of a
link spans the signal and the other 15 the noise. The direction is the peak of the MUSIC spectrum, searched on a 2°
grid and refined to 0.1°, with the steering vectors of the very array used by the ray tracer. The 4 usable waypoints
with the highest estimated SNR give 4 lines, and the source is their least squares crossing. A source with fewer than
4 usable waypoints is not localized; the tables give the share of localized sources next to the errors.

**Channel charting** ([docs/charting.md](docs/charting.md)). A source becomes a matrix with one row per waypoint, in
the fixed order of the flight, and zeros where the link is not usable. Two inputs are compared:

- `csi`: the whole channel, the least squares taps aligned on the detected preamble with phase and level fixed;
- `feat`: the spatial covariance and the angle delay profile, quadratic and therefore free of any residual phase.

A shared encoder turns every row into a short summary (convolutions along the delay and across the array), and a head
reads the summaries of the whole flight: `mlp`, `gru`, `lstm` or a Transformer (`tf`). The network is trained with
triplets: B closer to A than C, decided on the training sources, so the network sees the order of the distances and
never the metres. A small calibration network then maps the chart to x, y, z with the positions of 5% of the training
sources (the known ones), drawn 3 times; every error is the mean over the draws. Two references sit next to it: the
same network trained directly on all the true positions (the supervised reference), and kNN fingerprinting with k = 5
plus the centroid of the known sources, which do not train anything.

## How the models are chosen and evaluated

Every choice is made on the validation sources, and the test sources are touched once at the end
([docs/tuning.md](docs/tuning.md)):

1. **Tuning.** One Optuna study per scene, input and head: 24 studies of 50 trials on the serpentine at 20 m (10 Sobol
   points, then a multivariate TPE sampler, median pruning). Objective: median 3D error on the validation sources.
2. **Validation.** For the best trial of every study, the calibration network is chosen by a grid search on the known
   sources only, then the network is trained 8 more times in a cross validation over train and validation. The folds
   are the same for every model, so models are compared source by source with a paired bootstrap.
3. **Every model on every flight.** The best trials are trained again on every flight and on every level of the
   ablation, with the hyperparameters of the serpentine, and measured on the validation sources next to MUSIC4. This
   says whether the best model depends on the flight.
4. **Complexity.** The best networks at 1/4, 1/2 and 2 times their widths, and the PyTorch profiler on each: parameters,
   operations per source, inference time, memory, and where the time of a step goes.
5. **Choice.** One model for every scene, or one per kind of flight, approved by hand.
6. **Final models.** Trained on train and validation, measured once on the test sources, against MUSIC4, the supervised
   reference and kNN.

A difference counts as significant when the 95% interval of the paired bootstrap does not contain zero; with several
comparisons the 5% is divided among them.

## Results so far

The tuning and the validation are running on the CARA cluster (December 2026), so the tables of the networks are still
to come. What is already there:

**MUSIC4 on the test sources**, serpentine at 20 m (notebook `03_music`):

| Scene | Flight | Median 3D error | p95 | Localized |
|---|---|---|---|---|
| `plain` | `lawn20x20` | 1.33 m | 2.93 m | 100% |
| `plain` | `lawn40x40` | 2.67 m | 6.52 m | 100% |
| `rural` | `lawn20x20` | 1.28 m | 3.50 m | 100% |
| `rural` | `lawn40x40` | 2.21 m | | 89.9% |

Almost all the error of MUSIC4 is in height: on `lawn20x20` the horizontal median is 0.1 to 0.2 m and the vertical one
0.9 to 1.8 m, because the 4 strongest waypoints are the nearest ones and their lines are almost parallel in the
vertical plane. Where line of sight is missing it stops localizing: `corners` in `rural` at 20 m localizes no source.

**kNN on the validation sources**, serpentine at 20 m, 5% of the sources known (notebook `10_knn`): with the `feat`
fingerprint 4.2 m in `plain` and 6.6 m in `rural`, against 41 and 65 m of the centroid. With the `csi` fingerprint kNN
is no better than the centroid, and in `urbandlr` neither fingerprint beats it: there the distance between fingerprints
does not measure the distance between sources.

## Getting started

Python 3.12 and a CUDA GPU for the ray tracing and the training. On CARA PyTorch is the CUDA 13.0 build
(`requirements.txt`); the receiver and MUSIC4 run on processors.

    git clone git@github.com:alessia23-r/UAV_3D_source_localization.git
    cd UAV_3D_source_localization
    python3.12 -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt
    python -m pytest -q tests

Scenes, sources and layouts are in git; data and results are not. The raw files of the scenes go in `data/raw/` (the
OBJ of `rural` alone is 728 MB): `dgm1_669_5328.tif` and `atkis_clipped.gpkg` for `plain`, `dlr_site_v4.obj` for
`rural`, `DLR_Geom_3.stl` for `urbandlr`. They come from the Bavarian survey and from DLR and are not public.

MUSIC4 needs Sionna for its steering vectors, and Sionna needs the LLVM library on a machine without the CUDA backend.
On the processor nodes of CARA it is missing, so MUSIC4 runs on the spark (the DGX Spark of the department) and its
files are copied to CARA ([docs/music.md](docs/music.md)).

## Running everything

The long jobs are in `slurm/` and run from the root of the repository: `sbatch` on CARA, `bash` on the spark. Every
script skips what is already done, and every training saves its state every 30 minutes, so the same command after a
stop goes on from where it was. Jobs last at most one day (above one day CARA puts them in a queue of 40 jobs for the
whole cluster), and longer work goes in a chain of jobs that start one after the other:

    # data
    sbatch --array=0-4 slurm/raytracing.sh rural_lawn              # ray tracing, 5 nodes with 4 GPUs
    sbatch slurm/receiver.sh rural_lawn                            # receiver, MUSIC4 on every subset, inputs of the tuning

    # before the choice, validation sources
    bash slurm/chain.sh 10 slurm/tuning.sh all                     # the 24 studies
    bash slurm/chain.sh 3 slurm/validation.sh rural_lawn feat gru  # calibration network and cross validation of one model
    bash slurm/chain.sh 3 slurm/final.sh rural --all-models --val  # every model on every flight and on the ablation
    bash slurm/chain.sh 3 slurm/complexity.sh rural_lawn           # other widths and the profile
    sbatch slurm/knn.sh rural                                      # kNN and centroid

    # the choice, by hand
    python -m src.charting.common.choice                           # tables and a proposal
    python -m src.charting.common.choice --approve feat_gru        # writes it

    # test sources
    bash slurm/chain.sh 3 slurm/final.sh rural --all-models        # every model on every flight
    sbatch slurm/tuning.sh rural_lawn supervised                   # supervised reference on the chosen architecture
    sbatch slurm/validation.sh rural_lawn supervised
    bash slurm/chain.sh 3 slurm/final.sh rural --supervised
    sbatch slurm/knn.sh rural --test

On a node, `srun` always with `-n 1` (without it srun starts one copy per task), and long commands inside tmux. The
scripts, the partitions and the memory problems met on the way are in [docs/cara.md](docs/cara.md).

One training run outside the tuning:

    python -m src.charting.common.train --pipeline feat --scenario plain_lawn --name try --set model.head=gru

## Notebooks

Every notebook is written by a generator in `notebooks/make/` (`python notebooks/make/make_03_music.py`): change the
generator, never the notebook. A notebook reads what is in `results/` and skips what is not there yet. Run them on an
interactive node:

    srun -n 1 -p intel-h100 --gres=gpu:1 --cpus-per-task=8 -t 01:00:00 bash -c "source slurm/env.sh && jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 notebooks/04_tuning.ipynb"

| Notebook | What it shows |
|---|---|
| `00_scenes` | the scenes, the sources and the flights, top views and 3D, line of sight of every subset |
| `01_threshold` | the audibility threshold of the receiver, eta = -12 dB |
| `02_received` | usable links, delay and SNR of the received files |
| `03_music` | MUSIC4 on every scene, flight and height: errors, maps, why a source is not localized, the ablation |
| `04_tuning` | the 24 studies of the tuning, also while they run |
| `05_validation` | calibration network, cross validation, which models are really better |
| `06_trajectories` | every model on every flight and on the ablation, validation sources, against MUSIC4 |
| `07_complexity` | error against parameters and operations, the smallest equivalent network, the profile |
| `08_results` | the final models on the test sources, every flight, against MUSIC4 and the supervised reference |
| `09_chart_maps` | the charts and the error maps of the final models |
| `10_knn` | kNN fingerprinting and the centroid |
| `11_power` | sources at other transmit powers |

`notebooks/preliminary/` holds the screening before the tuning (a half circle flight) and the first trial of the power
study.

## Repository layout

```
configs/         defaults: scenes and flights (scenarios.json), the two pipelines (csi.json, feat.json)
experiments/     what to try on top of them: the tuning (tuning.json) and the calibration grid (calibration.json)
src/
    scene/       scene builders, layout of sources and waypoints, flights, line of sight
    dataset/     ray tracing with Sionna RT, in blocks
    receiver/    receiver of the drone: detection, SNR, taps, covariance
    music/       MUSIC, steering vectors, triangulation
    charting/
        common/  data, triplets, networks, training, calibration, tuning, validation, final models, kNN, complexity
        csi/     the csi input and its encoders
        feat/    the feat input (covariance and angle delay profile) and its encoders
    metrics/     errors, statistics, bootstrap, chart quality
    common/      constants of the system, split, subsets of the waypoints
slurm/           the long jobs, for CARA and the spark
notebooks/       the notebooks, their generators in make/, the screening in preliminary/
tests/           the tests and their reference files
docs/            the notes below
scenes/          built scenes, sources and layouts (in git)
data/            raw files, ray tracing, received files, input matrices (not in git)
results/         MUSIC4, tuning, validation, final models, kNN, figures, logs (not in git)
```

A map of the modules, file by file, is in [docs/code.md](docs/code.md).

## Documentation

| File | What it covers |
|---|---|
| [docs/pipeline.md](docs/pipeline.md) | from the raw scene to the final numbers, with the files each step reads and writes |
| [docs/scenarios.md](docs/scenarios.md) | the scenes, the sources, the flights at 20 and 100 m, the subsets and the ablation |
| [docs/music.md](docs/music.md) | MUSIC4 step by step, and what we learned from it |
| [docs/charting.md](docs/charting.md) | the two inputs, the networks, the triplets, the calibration, the memory |
| [docs/tuning.md](docs/tuning.md) | the order of the steps from the tuning to the final models, kNN and the centroid |
| [docs/power.md](docs/power.md) | the side study on sources at other transmit powers |
| [docs/cara.md](docs/cara.md) | the cluster, the scripts, the queues, the memory |
| [docs/code.md](docs/code.md) | what every module does |
| [docs/tests.md](docs/tests.md) | what every test checks |
| [docs/folders.md](docs/folders.md) | what every folder holds |

## Tests

    python -m pytest -q tests

Each test builds a small case whose answer is known (a synthetic scene, random numbers, a reference file) and checks
the result: the layouts rebuilt exactly, the ray tracing in blocks equal to one process, the `csi` input independent of
when the transmission started, the triplets, the shapes of the networks, a short training of both pipelines, a training
stopped and started again giving the same network, the tuning, the cross validation, the levels of the ablation, kNN.
They run on a laptop in a few minutes and skip what needs the raw data of a scene. The list is in
[docs/tests.md](docs/tests.md).
