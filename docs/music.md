# MUSIC4

The baseline. The drone estimates the direction of the source at every waypoint, and the 3D position is the point
closest to all the lines drawn from the drone along those directions. "4" is the number of waypoints it uses.

## The receiver side

The array is a horizontal 4 x 4 grid of dipoles at half a wavelength (28 GHz, about 5.4 mm) under the drone. The covariance of a link
is the average of y y^H over the samples of the preamble (`src/receiver`). The phase, the start time and the content of
the preamble are the same on all antennas, so they cancel in every product and only the differences between antennas
remain.

## Direction at one waypoint

`src/music/music.py`. With one source, the largest eigenvector of the covariance spans the signal and the other 15 span
the noise subspace E_n. The direction is the peak of

    P(phi, theta) = 1 / ||E_n^H a(phi, theta)||^2

searched on a 2 degree grid and then refined on a 0.1 degree grid around the peak. The steering vectors
(`src/music/steering.py`) use the element positions of Sionna's own array, so they match the dataset exactly. The
elevation is searched only below the drone: a horizontal array cannot tell above from below (`--el-up` searches both).

## From directions to a point

`src/music/triangulate.py`. Every usable waypoint gives a line from the drone along its direction. MUSIC4 keeps the 4
usable waypoints with the highest estimated SNR and takes the point closest to their lines in the least squares sense,

    (sum_k P_k) p = sum_k P_k q_k,    P_k = I - u_k u_k^T

A source with fewer than 4 usable waypoints is not localized. Its error is missing, and the tables report the share of
localized sources next to the errors of the localized ones.

## Running it

    python -m src.music.run rural_lawn --set test --workers 8
    python -m src.music.run rural_lawn --set test --waypoints half          a subset: the directions are read from the run with all the waypoints
    python -m src.music.run plain_lawn --set val --p-tx 10                   another transmit power ([power.md](power.md))

Output `results/music/<scenario>[_P<p>]_<set>[_<waypoints>].npz`: source ids, true and estimated positions, and the
direction found at every waypoint (`phi`, `theta`, NaN where the link is not usable).

The steering vectors come from Sionna, which needs the LLVM library on a machine without the CUDA backend. On CARA the
processor nodes do not have it (the `llvm` module there needs a newer C++ library than the system one), so MUSIC4 runs
on the spark and its files are copied to CARA:

    for w in thin1 thin2 thin3; do for s in val test; do python -m src.music.run plain_lawn --set $s --waypoints $w --workers 16; done; done
    rsync -aP results/music/*thin* radi_al@cara.dlr.de:project/UAV_3D_source_localization/results/music/

Section 7 of notebook `03_music` uses the steering vectors too, so that notebook is run on the spark.

## What we learned

Notebook 03 has the numbers. A few things that shape how to read them:

- Almost all the error is in height. On `lawn20x20` at 20 m the horizontal median is 0.1 to 0.2 m and the vertical one
  0.9 to 1.8 m. The 4 strongest links come from the waypoints nearest to the source, whose lines are almost parallel in
  the vertical plane.
- The array estimates directions far from the vertical badly. At 20 m with the 40 m grid the links MUSIC4 uses are
  about 68 degrees from the vertical and their direction error is about 2 degrees; at 100 m they are about 20 degrees
  from the vertical and the error is about 0.3 degrees (section 7).
- So height helps the sparse flights (`lawn40x40`, `square`, `corners` are better at 100 m) and hurts the dense one
  (`lawn20x20` is worse at 100 m, 1.93 against 1.33 m in `plain`): at 100 m the 4 nearest nodes of a 20 m grid all look
  almost straight down, and their lines cross badly in height (section 8).
- Where line of sight is missing MUSIC4 stops localizing: `corners` in `rural` at 20 m localizes no source.
