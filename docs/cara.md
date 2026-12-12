# CARA and the spark

The spark (DGX Spark of KN-SAN) is where the ray tracing and the receivers have run so far. CARA, the DLR cluster with
SLURM, is where the tuning and everything after it run. The scripts in `slurm/` work on both: `bash slurm/<script>.sh`
on the spark, `sbatch slurm/<script>.sh` on CARA, from the root of the repository.

## Scripts

| Script | Does | Resources |
|---|---|---|
| `raytracing.sh <scenario>` | ray tracing, one block of sources per GPU (`--array=0-4`: 5 nodes) | 4 GPUs per node |
| `receiver.sh <scenario>` | collect, receiver, MUSIC4 on every subset, input files of the tuning | processors only |
| `tuning.sh <scenario>` | the 8 studies (`--array=0-7`), one node each | 4 GPUs per node |
| `validation.sh <scenario>` | calibration network and cross validation of the best trials | GPUs |
| `complexity.sh <scenario>` | the same networks at other widths | GPUs |
| `final.sh <scene>` | final models on every flight, test sources | GPUs |
| `power.sh <scenario>` | the study of [power.md](power.md) | 1 GPU |

Every script skips what is already done, so the same command after a stop goes on. A job lasts at most 7 days; a study
that is not over is sent again with the same command and keeps its finished trials.

Useful commands: `squeue --me`, `scancel <job>`, `tail -f results/logs/<file>`, and
`sbatch --dependency=afterok:<job> ...` to start a job when another one ends.

## Partitions

`intel-h100`: 30 nodes with 4 H100 of 80 GB each. `rome-a100`: 10 nodes with 4 A100. The partition with processors only,
used by `receiver.sh`, is still to be checked (`rome` in the script). CARA is closed from 23 December at 16:00 to
4 January at 10:00; jobs sent before keep running.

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
