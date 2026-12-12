# Channel charting

A network maps the measurements of one source, at all the waypoints of the flight, to a point of a 32 dimensional
chart. It never sees a position: during the training it only learns which of two sources is nearer to a third. A small
second network, trained on 5% of the sources whose position is known, then maps the chart to metres.

## Inputs

Both pipelines start from the least squares taps of the receiver: 16 antennas x 124 taps per link. The matrix of a
scenario is sources x waypoints x numbers per link, written once in `data/inputs/` (float32) and read memory mapped.
Rows of waypoints that are not usable are set to zero and masked.

`csi` (`src/charting/csi/input.py`), the whole CSI, 3968 numbers per link (Re and Im of every tap):

- every tap divided by its own noise scale, so the noise level is the same on all taps;
- the taps rotated so that the lag found by the preamble search is tap 0, as a real receiver cuts its window;
- the common phase removed (strongest antenna at the strongest tap made real and positive);
- one norm per source over its usable waypoints: the level of the transmission goes away, the power differences
  between waypoints stay.

`feat` (`src/charting/feat/features.py`), covariance and angle delay profile, 2240 numbers per link:

- covariance R of the whitened taps, divided by its trace: 256 numbers;
- angle delay profile: the taps seen through 16 DFT beams, shifted so that the strongest tap is at index 0, unit norm:
  16 beams x 124 taps.

Both are normalised link by link, so the start time, the phase and the level of the transmission do not enter. The
whole matrix is standardised with one mean and one deviation per number, computed on the train sources.

## Networks

The same plan in both pipelines (`src/charting/common/blocks.py`, `csi/models.py`, `feat/models.py`):

1. a row encoder, the same weights on every waypoint, gives a short summary of each usable link. The tuning uses
   `array`: 3D convolutions over the 4 x 4 antenna grid (or the 4 x 4 grid of beams) and the delay.
2. a head reads the summaries of all the waypoints in flight order and gives the chart point:
   `mlp` (summaries side by side), `gru` and `lstm` (bidirectional, along the flight), `tf` (Transformer, one token
   per waypoint).

`feat` has two branches, covariance and profile, each with its encoder and head; their two charts are fused, and each
branch chart also gets its own triplet loss with weight `loss.aux` = 0.25.

## Training: triplets

`src/charting/common/triplets.py`. A triplet (A, B, C) says that B is closer to A than C, decided with the true
positions of the train sources; the network only sees the order, never the metres. Half of a batch are local triplets
(B among the 20 nearest neighbours of A), the rest use distance bands around A with edges 5, 10, 20, 40 and 80 m (B in a
band, C in a farther one). The loss pushes the chart distance A to B below A to C by a margin of 1
(`src/charting/common/losses.py`).

## Calibration

`src/charting/common/calibrate.py`. With the network frozen, a small net (one hidden layer of 1024, ReLU) learns chart
to x, y, z on 5% of the train sources, the known ones. The draw of the known sources changes the result, so it is
repeated 3 times (seeds 100, 101, 102) and every error is the mean over the draws.

## Evaluation

A source is evaluated if it has at least one usable waypoint among the kept ones; unlike MUSIC4 the network gives a
position to every such source. Errors are those of `src/metrics/metrics.py`, plus the quality of the chart itself
(trustworthiness, continuity, Kruskal stress against the true positions).

## The supervised reference

`src/charting/common/supervised.py`: the same network learns the true position of every train source directly, with one
linear layer at the end and no calibration. It says how much is lost by learning only the order of the distances and
knowing 5% of the positions.

## One run

    python -m src.charting.common.train --pipeline feat --scenario plain_lawn --name try --set model.head=gru

Defaults in `configs/<pipeline>.json`, output in `results/charting/<scenario>/<pipeline>/<name>/` (config, metrics,
errors per draw, chart, weights, log).

## Memory

The training normally puts the whole standardised matrix on the GPU in float16 and takes the batches from there. When
it would take more than 40% of the GPU memory (`urbandlr`: 78 GB for `csi`, 44 GB for `feat`) the matrix stays on the
host and every batch is read, standardised and moved to the GPU when it is needed (`HostInputs` in
`src/charting/common/train.py`). The operations are the same, in the same order, with the same mean and deviation, so
the batches hold the same numbers bit for bit and the training gives the same network (`tests/test_host_inputs.py`).
Only the speed changes. `CHART_INPUTS=gpu` or `host` forces one of the two.
