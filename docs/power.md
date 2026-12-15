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

`src/charting/common/power.py`. For now only a trial with the default config, kept as a preliminary:
`notebooks/preliminary/preliminary_power.ipynb`, results in `old/preliminary/results/power/`. The definitive study, with
the model chosen after the tuning, will get its own notebook. One scenario (`plain_lawn`, `lawn20x20` at 20 m), one network
(`feat`, `gru`, the default config of the tuning, no tuning), validation sources only. The ray tracing does not change:
the receiver is run again with another transmit power, same noise.

Networks: `P0`, `P10`, `P20`, `P30` (all train sources at that power) and `mix` (each train source at one of these
powers, drawn at random). Test conditions: every validation source at one power, and `mix` with a new random draw.
Ways to localize in every condition: each network alone, calibrated with the known sources at the power of the
condition; the ensemble of `P0` ... `P30`, every expert calibrated with the same known sources transmitting at its own
power and every source localized by one expert: `ens_true` the expert of its true power, `ens_est` the expert of the
power estimated at the receiver from the largest SNR among the usable waypoints; MUSIC4 at the same power.

The notebook, one figure per section: power classes at the receiver; train at one power and test at another (matrix);
the range of the networks trained at 20 and at 10 dBm (`RANGE_NETS`); the ensemble at fixed powers; sources at random
powers (`mix`, the ensembles, the single networks, MUSIC4); a summary. A range is tested on sources at 0, 5, 10, 14, 17,
20, 23, 26 and 30 dBm, and a power counts as covered when the network is not worse there than at its own power by more
than 10% of its median there (upper end of the 95% interval of the paired difference below that margin). `MARGIN` in
the first cell sets the tolerance.

## Running it

    sbatch slurm/power.sh plain_lawn            on CARA: received files and MUSIC4 at every power, then the networks
    sbatch slurm/power.sh plain_lawn feat gru --root old/preliminary/results/power      the preliminary trial

Output in `results/power/<scenario>/<pipeline>_<head>/`; a second run only reads what is there. The input files of the
other powers are called `<scenario>_P<p>_...` and take about 30 GB more on the disk.
