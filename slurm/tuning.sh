#!/bin/bash
#SBATCH --job-name=tuning
#SBATCH --partition=intel-h100
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=1-00:00:00
#SBATCH --output=results/logs/slurm_%x_%A_%a.out
# One study of the tuning on one node, a worker per GPU (src/charting/common/tuning.py), after slurm/receiver.sh:
#     sbatch slurm/tuning.sh rural_lawn feat gru              one study
#     sbatch --array=0-7 slurm/tuning.sh rural_lawn           the 8 studies of the scenario, one node each
#     sbatch --array=0-7%3 slurm/tuning.sh rural_lawn         the same, at most 3 nodes together
#     sbatch slurm/tuning.sh rural_lawn supervised            the supervised reference, on the chosen architecture (choice.py)
# The same command again goes on after a stop; a trial goes on from its last save (every 30 min).
# 1 day and not 7: above 1 day CARA puts the job in the QOS intel_h100_long, at most 40 jobs for the whole cluster
# (14 December: all 40 taken for 3.7 days); up to 1 day it is the QOS normal, with no limit. Use slurm/chain.sh.
set -euo pipefail
source slurm/env.sh
SC=${1:?scenario}
if [ "${2:-}" = supervised ]; then
  echo "$SC supervised"
  python -m src.charting.common.tuning --scenario "$SC" --supervised
  exit
fi
if [ $# -ge 3 ]; then
  PIPE=$2 HEAD=$3
else
  ALL=(feat\ gru feat\ mlp feat\ lstm feat\ tf csi\ gru csi\ mlp csi\ lstm csi\ tf)
  read -r PIPE HEAD <<< "${ALL[${SLURM_ARRAY_TASK_ID:?use --array=0-7 or give pipeline and head}]}"
fi
echo "$SC $PIPE $HEAD"
python -m src.charting.common.tuning --scenario "$SC" --pipeline "$PIPE" --head "$HEAD"
