#!/bin/bash
#SBATCH --job-name=complexity
#SBATCH --partition=intel-h100
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=1-00:00:00
#SBATCH --output=results/logs/slurm_%x_%A_%a.out
# Study on the complexity: the best trial of a study 4 and 2 times narrower and 2 times wider (a network per GPU),
# plus the profile of the best trial itself (<trial>/profile/, TensorBoard).
# It uses the calibration network chosen by validation.sh, so it waits for calibration.json of every model.
#     sbatch slurm/complexity.sh rural_lawn feat gru              one model
#     sbatch --array=0-7 slurm/complexity.sh rural_lawn           the 8 models, one node each (same order as tuning.sh)
#     sbatch slurm/complexity.sh rural_lawn                       all the models of the scenario on one node
# The same command again goes on after a stop (trainings resume from their last save), so with 1 day per job use a chain:
#     bash slurm/chain.sh 3 slurm/complexity.sh rural_lawn feat gru
set -euo pipefail
source slurm/env.sh
SC=${1:?scenario}
WHICH=(--best --scenario "$SC")
if [ $# -ge 3 ]; then
  WHICH+=(--model "$2_$3")
elif [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then
  ALL=(feat_gru feat_mlp feat_lstm feat_tf csi_gru csi_mlp csi_lstm csi_tf)
  WHICH+=(--model "${ALL[$SLURM_ARRAY_TASK_ID]}")
fi
echo "${WHICH[@]}"
python -m src.charting.common.scaling "${WHICH[@]}"
