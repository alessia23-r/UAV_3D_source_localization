# Tests

    python -m pytest -q tests

A test builds a small case whose answer is known (a synthetic scene, random numbers, a reference file) and checks the
result. They run on a laptop in a few minutes; the ones that need the raw data of a scene are skipped where it is
missing. Every change to the code is delivered with the tests it touches, and the number that must pass.

| File | Checks |
|---|---|
| `test_alloc.py` | the allocator of torch is set to expandable segments, and a value already in the environment is kept |
| `test_scene.py` | the circle layouts of the first version are rebuilt exactly (`tests/reference/`); `lawn100` has the nodes and the subsets of `lawn20x20`, at 100 m, with the same sources |
| `test_generate.py` | ray tracing in blocks: every source in exactly one block, the same links as with one process |
| `test_received.py` | receiver on a scenario traced in blocks: the right links, independent of the number of processes |
| `test_input.py` | the `csi` input does not depend on when the transmission started nor on its phase |
| `test_matrix.py` | the input matrix of a subset gives the same numbers from the full file and from its own file |
| `test_models.py` | shapes of the networks of both pipelines |
| `test_triplets.py` | triplets follow the true distances |
| `test_train_smoke.py` | a short training of both pipelines runs end to end and learns something |
| `test_host_inputs.py` | inputs left on the host give the same batches, the same weights and the same chart as on the GPU |
| `test_calibration.py` | the calibration network is chosen with the known sources only |
| `test_tuning.py` | every proposal of the search space is inside it and gives a working network |
| `test_trial.py` | one trial of the tuning on a small scene, and the count of the operations |
| `test_study.py` | a study: number of trials, Sobol first, several workers, restart after a stop |
| `test_per_row.py` | the encoder in pieces gives the same outputs and gradients as all the rows at once, with less memory |
| `test_resume.py` | a training stopped and started again from its save gives the same network and chart as one never stopped (also on the GPU) |
| `test_chain.py` | `slurm/chain.sh`: every link waits for the previous one of its study, `all` gives the 24 studies |
| `test_crossval.py` | every train and validation source is left out once, the test sources never appear; a fold stopped goes on with the same errors |
| `test_scaling.py` | the complexity study changes only the widths; a network stopped goes on with the same result; the profiler writes its summary, its tables and two traces, and the GPU busy time is a union of intervals |
| `test_supervised.py` | the supervised reference gives positions and goes through tuning and cross validation |
| `test_final.py` | one architecture for all scenes; every flight at 20 m and at 100 m and the levels of the ablation in the plan; every model on every flight without the choice (`--all-models`), on the val sources with `--val` |
| `test_thin.py` | the levels of the ablation: sizes, nested, in flight order, evenly spaced |
| `test_knn.py` | kNN: the same neighbours as a plain search, the known sources of the calibration, k = 5 in the results, the k chosen on the val sources kept as a reference, the centroid |
| `test_power.py` | input files of another power, inputs mixed source by source, the power study on a small scene |
