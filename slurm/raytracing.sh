#!/bin/bash
#SBATCH --job-name=raytracing
#SBATCH --partition=intel-h100
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=3-00:00:00
#SBATCH --output=results/logs/slurm_%x_%A_%a.out
# Ray tracing of a scenario, one block of sources per GPU (src/dataset/generate.py):
#     sbatch --array=0-4 slurm/raytracing.sh rural_lawn        5 nodes, 20 blocks
#     sbatch slurm/raytracing.sh rural_lawn                    1 node, 4 blocks
# Other options go to generate.py (test: --n-sources 40 --name test). The same command again goes on after a stop, also
# with another number of nodes, but only when the first one is over.
set -uo pipefail
source slurm/env.sh
SC=${1:?scenario}; shift
IFS=, read -ra GPU <<< "${CUDA_VISIBLE_DEVICES:?no GPU}"
PARTS=$(( ${SLURM_ARRAY_TASK_COUNT:-1} * ${#GPU[@]} ))
FIRST=$(( (${SLURM_ARRAY_TASK_ID:-0} - ${SLURM_ARRAY_TASK_MIN:-0}) * ${#GPU[@]} ))
PID=()
for g in "${!GPU[@]}"; do
  P=$(( FIRST + g ))
  echo "GPU ${GPU[$g]}: $SC part $P of $PARTS"
  CUDA_VISIBLE_DEVICES=${GPU[$g]} python -m src.dataset.generate "$SC" --part "$P" --parts "$PARTS" "$@" \
    >> "results/logs/rt_${SC}_${P}_of_${PARTS}.log" 2>&1 &
  PID+=($!)
done
BAD=0
for p in "${PID[@]}"; do wait "$p" || BAD=1; done
echo "$(date '+%F %T')  end, errors: $BAD (results/logs/rt_${SC}_*)"
exit $BAD
