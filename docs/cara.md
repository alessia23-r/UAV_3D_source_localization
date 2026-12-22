# CARA and the spark

The spark (DGX Spark of KN-SAN) is where the ray tracing and the receivers have run so far. CARA, the DLR cluster with
SLURM, is where the tuning and everything after it run. The scripts in `slurm/` work on both: `bash slurm/<script>.sh`
on the spark, `sbatch slurm/<script>.sh` on CARA, from the root of the repository.

## Scripts

| Script | Does | Resources |
|---|---|---|
| `raytracing.sh <scenario>` | ray tracing, one block of sources per GPU (`--array=0-4`: 5 nodes) | 4 GPUs per node |
| `receiver.sh <scenario>` | collect, receiver, MUSIC4 on every subset, input files of the tuning; MUSIC4 needs Sionna, so on the spark ([music.md](music.md)) | processors only |
| `tuning.sh <scenario>` | the 8 studies (`--array=0-7`), one node each | 4 GPUs per node, 1 day |
| `validation.sh <scenario>` | calibration network and cross validation of the best trials | 4 GPUs, 1 day |
| `final.sh <scene> --all-models --val` | every model on every flight, val sources (before the choice) | 4 GPUs, 1 day |
| `complexity.sh <scenario>` | the same networks at other widths, and the profile of the best ones | 4 GPUs, 1 day |
| `final.sh <scene> --all-models` | every model on every flight, test sources | 4 GPUs, 1 day |
| `knn.sh <scene>` | kNN and centroid on every flight, val sources (`--test` after the final models) | 1 GPU, 1 day |
| `power.sh <scenario>` | the study of [power.md](power.md) | 1 GPU, 1 day |
| `chain.sh <n> <script> ...` | the same job n times, each link after the previous one | |

Every script skips what is already done, so the same command after a stop goes on, and a training goes on from its
last save. Jobs last at most one day: above one day CARA puts them in the QOS `intel_h100_long`, 40 jobs for the whole
cluster and often full, while up to one day the QOS `normal` has no limit. Longer work goes in a chain
([tuning.md](tuning.md)). The nodes with H100 want at least one GPU per job.

Useful commands: `squeue --me`, `scancel <job>`, `tail -f results/logs/<file>`, and
`sbatch --dependency=afterok:<job> ...` to start a job when another one ends. Counts of the jobs by state:
`squeue -u $USER -h -o "%T %r %j" | sort | uniq -c`.

Commands on a node (`srun`) always with `-n 1`: without it srun started one copy of the program per task. Long ones go
inside tmux. Notebooks run on an interactive node, one at a time (the interactive QOS allows one job of one hour):

    srun -n 1 -p intel-h100 --gres=gpu:1 --cpus-per-task=8 -t 01:00:00 bash -c "source slurm/env.sh && jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 notebooks/04_tuning.ipynb"

## Partitions

`intel-h100`: 30 nodes with 4 H100 of 80 GB each. `rome-a100`: 10 nodes with 4 A100. `rome`: processors only, used by
`receiver.sh`. Sionna cannot be imported there nor on the login node (no LLVM library), which stops MUSIC4: it runs on
the spark ([music.md](music.md)). CARA is closed from 23 December at 16:00 to 4 January at 10:00; jobs sent before keep
running, so everything that must run over the holidays goes in the queue before.

## Nodes whose GPUs do not work

From 20 December 2026, after the new image of the nodes (Image v36), some nodes of `intel-h100` accepted jobs while
CUDA did not start on them ("CUDA unknown error"): gpu15, 16 and 20 on 20 December, gpu23, 24, 28, 29 (just back in
service), 35 and 40 on 22 December. A job there did nothing for a whole day, and the next link of its chain often
started on the same node, just freed. The same nodes worked again some hours later, also with all 4 GPUs.

So every job with GPUs starts with a check (`slurm/env.sh`, functions in `slurm/nodes.sh`): a tiny operation on each GPU,
3 tries 2 minutes apart. If it fails, the node is added to the excluded nodes (`ExcNodeList`) of my waiting jobs that
can start now (not those still waiting for another job, except the next link of this one: when they start, their own
check excludes the node again if needed; `scontrol update` takes one job per call on CARA, so a thousand jobs took about
an hour), a test of the node is queued for 2 hours later (`slurm/nodecheck.sh`, the whole node) and the job ends: the next
link goes on elsewhere, about 5 minutes lost instead of a day. During the job the check runs every 10 minutes (after the
first 30); two failures in a row stop the job the same way, the trainings go on from their last save. The test puts the
node back for every waiting job when its 4 GPUs work, otherwise it comes again 2 hours later. A full GPU ("out of
memory") counts as working. History in `results/logs/bad_nodes.txt`. By hand:

    bash slurm/nodes.sh list                       excluded nodes of the waiting jobs, tests in the queue
    bash slurm/nodes.sh exclude gpu35              bash slurm/nodes.sh include gpu35
    bash slurm/nodes.sh retest gpu35 0             a test of gpu35 as soon as it is free

`GPU_CHECK=0` turns the check off for one job.

## Memory: what we learned

Ray tracing. The memory of a Sionna process grows with every pair it traces, about 0.23 MB per pair; the code itself
keeps nothing. On 10 December six processes reached about 19 GB each and filled the 121 GB of the spark, which froze.
Since then every process stops after 30000 new pairs (`generate.py --max-new`, exit code 3) and a loop starts it again
with empty memory; `raytracing.sh` does this on every GPU. On the spark six or ten processes now stay between about 15
and 35 GB in all.

Training. The tuning normally keeps the whole input matrix on the GPU. For `urbandlr` it does not fit (78 GB for
`csi` in float16, 44 GB for `feat`, plus the training itself), so it stays on the host and the batches are moved one at a
time, with identical results ([charting.md](charting.md)). The worker logs of the tuning write the memory after every
trial, so a slow growth would show up early.

## On the spark

    ps -eo comm,args | awk '$1 ~ /^python/ && /generate/' | wc -l      processes of the ray tracing
    free -h                                                            look at "available" and at the swap

The clock of the spark is one hour behind Berlin. The GPU saturates at about 100 pairs per second on `urbandlr` and
about 140 to 160 when a lighter scene runs next to it.
