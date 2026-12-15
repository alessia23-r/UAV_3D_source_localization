# Sources at another transmit power

A side study, outside the main pipeline: everything else runs at 20 dBm. The question is whether a network trained with
every source at 20 dBm still localizes sources that transmit more weakly or more strongly, and what helps if it does not.

## Why it matters

Phones of power class 3 transmit at most 23 dBm (class 2: 26 dBm), and the network of the operator lowers their power
down to -40 dBm when they are near their base station. So in a real deployment the sources would not all transmit at
20 dBm, and 20 dBm is close to the favourable end.

The network already sees links of every quality at 20 dBm, because the SNR changes with the distance and the blockage.
What it never sees is a weak source: a change of power moves all the links of a source by the same number of dB, so at
0 dBm even the nearest link is weak and the far ones fall below eta. The inputs are normalised link by link, so the
level itself does not reach the network; the noise and the number of usable waypoints do.

## Setup

`src/charting/common/power.py`, notebook `power_test`. The first run on the spark (14 December 2026, default config) is kept as
a preliminary: `notebooks/preliminary/preliminary_power.ipynb`, results in `old/preliminary/results/power/`. One scenario (`plain_lawn`, `lawn20x20` at 20 m), one network
(`feat`, `gru`, the default config of the tuning, no tuning), validation sources only. The ray tracing does not change:
the receiver is run again with another transmit power, same noise.

Networks: `P0`, `P10`, `P20`, `P30` (all train sources at that power) and `mix` (each train source at one of these
powers, drawn at random). Test conditions: every validation source at one power, and `mix` with a new random draw.
Ways to localize in every condition: each network alone; `ens_true`, the network of the true power of the source;
`ens_est`, the network of the power estimated at the receiver from the largest SNR among the usable waypoints; MUSIC4 at
the same power.

Section 5 of the notebook gives the range of powers that the network trained at 20 dBm covers. It is tested on sources
at 0, 5, 10, 14, 17, 20, 23, 26 and 30 dBm, and a power counts as covered when the network is not worse there than at
20 dBm by more than 10% of its median (upper end of the 95% interval of the paired difference below that margin).
`MARGIN` in the first cell sets the tolerance.

## Running it

    sbatch slurm/power.sh plain_lawn            on CARA: received files and MUSIC4 at every power, then the networks

Output in `results/power/<scenario>/<pipeline>_<head>/`; a second run only reads what is there. The input files of the
other powers are called `<scenario>_P<p>_...` and take about 30 GB more on the disk.
