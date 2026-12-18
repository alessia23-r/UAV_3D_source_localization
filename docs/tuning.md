# From the tuning to the final models

The order is fixed so that the test sources are touched only once, at the very end: every choice (hyperparameters,
calibration network, architecture, model per flight, k of kNN) is made on the validation sources.

## Jobs of one day, in chains

Every GPU job lasts at most one day (`--time=1-00:00:00`): above one day CARA puts it in the QOS `intel_h100_long`,
40 jobs for the whole cluster and often full. A training saves its state every 30 minutes (network, optimiser,
scheduler, step, random generators: `train.Resume`) and the same command after the time limit goes on from there, with
the same numbers as a training never stopped (`tests/test_resume.py`). Long work is sent as a chain of jobs, each one
starting when the previous ends:

    bash slurm/chain.sh 10 slurm/tuning.sh all                     the 24 studies, 10 links of one day each
    bash slurm/chain.sh 3 slurm/validation.sh plain_lawn feat gru  one model

The job ids go to `results/logs/chain_<date>.txt`. A link that finds its work done ends at once.
Every job stops all its processes 15 minutes before its time limit (`slurm/env.sh`): left to Slurm at the limit,
processes still busy on the GPU could not be killed and the node was taken out of service ("Kill task failed").
With `CHAIN_AFTER=<job id>` the first link waits for that job too: the validation of a study can wait in the queue
after the last link of its tuning, and it starts only if the study is complete (`tuning.py --done`):

    CHAIN_AFTER=<last tuning link> bash slurm/chain.sh 3 slurm/validation.sh urbandlr_lawn feat gru

## 1. Tuning

`src/charting/common/tuning.py`, rules and search space in `experiments/tuning.json`. One Optuna study per scenario,
pipeline (`csi`, `feat`) and head (`mlp`, `gru`, `lstm`, `tf`): 8 studies per scene, 24 in all, every one on `lawn20x20`
at 20 m.

- 50 trials per study: the first 10 are points of a Sobol sequence, the same for every study, so the space is covered
  evenly; the other 40 come from a multivariate TPE sampler.
- Objective: median 3D error on the validation sources, mean over the 3 draws of the known sources.
- Pruning: a trial is checked at 50% and 75% of its steps (one draw) and stopped if it is worse than the median of the
  others; never during the first 10 trials.
- Space: steps 8000, 16000 or 32000; batch 256, 512 or 1024; learning rate 1e-4 to 3e-3 (log); warmup 0, 5, 10 or 20%;
  weight decay 1e-4 to 3e-1 (log); dropout in the head 0 to 0.3; ReLU or GELU; encoder filters 16, 32 or 64, summary
  32, 64 or 128, kernel along the delay 3, 5 or 7; plus 2 or 3 parameters of the head (widths up to 2048 neurons, 512 of
  memory, 512 of Transformer width). Triplets and loss stay fixed. Widened on 18 December 2026: in the first tuning
  (steps up to 16000, batch up to 512; results in `old/tuning_16k/`) most best trials sat at the border of the space.
- On CARA a study takes one node: 4 workers, one per GPU, ask Optuna for the next trial when they finish one.
- Every trial records its complexity too: parameters, operations per source, time per step, peak memory, inference time.

The same command after a stop keeps the finished trials, and a trial that was running goes on from its last save.
Output in `results/optuna/<scenario>/<pipeline>_<head>/`: the Optuna database, `trials.csv`, one folder per trial, a log
per worker with the memory after every trial. Notebook `04_tuning`.

## 2. Validation

`slurm/validation.sh`, notebook `05_validation`. For the best trial of every study:

- the calibration network is chosen again with a cross validation on the known sources only (`calib_tuning.py`,
  grid in `experiments/calibration.json`);
- the network is trained 8 more times, each time without one eighth of the train and validation sources, and measured
  on the sources it left out (`crossval.py`). Every source then has an error from a network that never saw it, and the
  folds are the same for every model, so models can be compared source by source with a paired bootstrap. A fold
  saves its training (`cv/fold_<k>_resume.pt`) and goes on after a stop.

## 3. Every model on every flight (validation sources)

`slurm/final.sh <scene> --all-models --val`, notebook `06_trajectories`. The best trial of each of the 8 studies of a
scene is trained again from zero on every flight, with the hyperparameters found on the serpentine (no new tuning) and
the calibration network of step 2, so it waits for `validation.sh`. Trained on the train sources, measured on the
validation sources, output in `results/trajectories/<scenario>/<waypoints>/<pipeline>_<head>/`.

The flights are those of MUSIC4 (the serpentine, `lawn40x40` and the named subsets, at 20 m and at 100 m) plus the
ablation on the number of waypoints at 20 m (`thin<k>`, [scenarios.md](scenarios.md)); a level equal to another flight
(`thin2` is `lawn40x40` in plain and rural) is not trained twice. A network costs in proportion to its usable
waypoints, so the short flights are cheap: in plain 12 flights x 8 models = 96 networks.

The question is whether the best model depends on the flight, for example a sparse flight wanting another head than
the whole serpentine. The hyperparameters were tuned on the serpentine, so on the other flights they may not be the
best ones for any model.

## 4. Complexity

`slurm/complexity.sh <scenario>`, notebook `07_complexity`, on the validation sources. It does not depend on the
choice, but it waits for the calibration network chosen for every model (the first part of `validation.sh`), which it
uses like the cross validation and the trajectories. Parameters and operations are given for the large network, for
the calibration network and for the two together.

- The best network of every study trained again at 1/4, 1/2 and 2 times its widths, everything else unchanged
  (`scaling.py`), with its parameters, operations per source and inference time (`complexity.py`).
- The PyTorch profiler on the best trial of every study (`complexity.profile`): 4 training steps recorded after 4 of
  warm up, then the placement of one source. It gives the wall time of a step, the share of it in which the GPU works
  (union of the intervals of its kernels and copies), the forward time of every part of the network (the encoder of
  the waypoints `rows`, the `head`, the `fusion` of feat; timed with CUDA events) and the peak memory. Output in
  `<trial>/profile/`: `summary.json`, `train.txt` and `infer.txt` (the 30 heaviest operations) and `tb/`, the traces:
  `tensorboard --logdir <trial>/profile/tb` (with the port forwarded) or a `.pt.trace.json` dropped on ui.perfetto.dev.

## 5. The choice

`python -m src.charting.common.choice` prints the tables of the cross validation and proposes one pipeline and head for
all the scenes. Every metric (median, p90, p95, RMSE, MAE) of a model is divided by the best one of that scene, and
the score is the mean of these ratios over metrics and scenes, so no scene decides alone. Nothing is written until the
choice is approved by hand: `choice --approve feat_gru`. The hyperparameters stay those that each scene found.
Notebook `06_trajectories` says whether one model fits every flight or the choice should depend on the kind of flight
(for example on its number of waypoints); that decision is taken on the validation sources too.

## 6. Supervised reference

On the chosen architecture the supervised reference gets its own tuning and cross validation, with the same rules
(`tuning.sh <scenario> supervised`, `validation.sh <scenario> supervised`).

## 7. Final models

`slurm/final.sh <scene> --all-models`: the only step that uses the test sources. Every model is trained again from zero
on train and validation (80% of the sources) with its hyperparameters, on every flight of step 3, and measured on the
test sources, output in `results/final/`. Computing them is not looking at them: they can run before the choice (for
example before CARA closes for the holidays), and only those of the chosen models are read afterwards.
`final.sh <scene> --supervised` adds the supervised reference on every flight, after the choice. Notebooks
`08_results` and `09_chart_maps`.

## 8. References without a network

`slurm/knn.sh <scene>` then `--test`, notebook `10_knn` (`src/charting/common/knn.py`). kNN fingerprinting: the
fingerprint of a source is the input of a pipeline, flattened, and a source is placed at the mean position of the k
known sources with the nearest fingerprint. The known sources are the same draws as the calibration of the charting,
from 1% to all of them: at 5% kNN knows what the charting models know, at 100% what the supervised reference knows.
k = 5 everywhere, a classical value of the first fingerprinting systems: a design choice, not tuned (on the validation
sources k = 3 and k = 5 are equal over all the cases). Next to it the centroid: every source at the mean position of the known sources, a method that does not look
at the signal; a kNN close to it does not use its fingerprint.

## The `experiments` folder

`configs/` holds the defaults (`csi.json`, `feat.json`, `scenarios.json`); `experiments/` says what to try on top of
them: `tuning.json`, the search space and the rules of the tuning (read by `tuning.py` and by `receiver.sh`, which writes
the input files of the scenarios listed there), and `calibration.json`, the grid of the calibration network. The
experiment files of the screening before the tuning (`input.json`, `csi/half_right.json`, `feat/half_right.json`, read by
`src/charting/common/queue.py`) were moved to `old/experiments/` on 12 December: nothing in the current pipeline uses
them, they record how the preliminary results were made.
