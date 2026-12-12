# From the tuning to the final models

The order is fixed so that the test sources are touched only once, at the very end.

## 1. Tuning

`src/charting/common/tuning.py`, rules and search space in `experiments/tuning.json`. One Optuna study per scenario,
pipeline (`csi`, `feat`) and head (`mlp`, `gru`, `lstm`, `tf`): 8 studies per scene, 24 in all, every one on `lawn20x20`
at 20 m.

- 50 trials per study: the first 10 are points of a Sobol sequence, the same for every study, so the space is covered
  evenly; the other 40 come from a multivariate TPE sampler.
- Objective: median 3D error on the validation sources, mean over the 3 draws of the known sources.
- Pruning: a trial is checked at 50% and 75% of its steps (one draw) and stopped if it is worse than the median of the
  others; never during the first 10 trials.
- Space: steps 4000, 8000 or 16000; batch 128, 256 or 512; learning rate 1e-4 to 3e-3 (log); warmup 0, 5 or 10%; weight
  decay 1e-4 to 1e-1 (log); dropout in the head 0 to 0.3; ReLU or GELU; encoder filters 16, 32 or 64, summary 32, 64 or
  128, kernel along the delay 3, 5 or 7; plus 2 or 3 parameters of the head. Triplets and loss stay fixed.
- On CARA a study takes one node: 4 workers, one per GPU, ask Optuna for the next trial when they finish one.

The same command after a stop keeps the finished trials. Output in `results/optuna/<scenario>/<pipeline>_<head>/`:
the Optuna database, `trials.csv`, one folder per trial, a log per worker with the memory after every trial.
Notebook `05_tuning`.

## 2. Validation

`slurm/validation.sh`, notebook `06_validation`. For the best trial of every study:

- the calibration network is chosen again with a cross validation on the known sources only (`calib_tuning.py`,
  grid in `experiments/calibration.json`);
- the network is trained 8 more times, each time without one eighth of the train and validation sources, and measured
  on the sources it left out (`crossval.py`). Every source then has an error from a network that never saw it, and the
  folds are the same for every model, so models can be compared source by source with a paired bootstrap.

## 3. One architecture for all the scenes

`python -m src.charting.common.choice` prints the tables and proposes one pipeline and head. Every metric (median, p90,
p95, RMSE, MAE) of a model is divided by the best one of that scene, and the score is the mean of these ratios over
metrics and scenes, so no scene decides alone. Nothing is written until the choice is approved by hand:
`choice --approve feat_gru`. The hyperparameters stay those that each scene found.

## 4. Supervised reference and complexity

On the chosen architecture the supervised reference gets its own tuning and cross validation, with the same rules.
`complexity.sh` trains the best networks again at 1/4, 1/2 and 2 times their width (notebook `07_complexity`).

## 5. Final models

`slurm/final.sh <scene>`: the only step that uses the test sources. The chosen model is trained again from zero on train
and validation (80% of the sources) with its hyperparameters, on every flight of the scene, at 20 m and at 100 m, and
measured on the test sources. No flight other than `lawn20x20` at 20 m gets its own tuning, so the other results are a
lower bound. Notebooks `04_chart_maps` and `08_results`.

## The `experiments` folder

`configs/` holds the defaults (`csi.json`, `feat.json`, `scenarios.json`); `experiments/` says what to try on top of
them: `tuning.json`, the search space and the rules of the tuning (read by `tuning.py` and by `receiver.sh`, which writes
the input files of the scenarios listed there), and `calibration.json`, the grid of the calibration network. The
experiment files of the screening before the tuning (`input.json`, `csi/half_right.json`, `feat/half_right.json`, read by
`src/charting/common/queue.py`) were moved to `old/experiments/` on 12 December: nothing in the current pipeline uses
them, they record how the preliminary results were made.
