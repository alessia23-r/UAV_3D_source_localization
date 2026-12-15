#!/bin/bash
#SBATCH --job-name=validation
#SBATCH --partition=intel-h100
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=1-00:00:00
#SBATCH --output=results/logs/slurm_%x_%A_%a.out
# After the tuning, for the best trial of a study: choice of the calibration network, then cross validation (a fold per GPU).
#     sbatch slurm/validation.sh rural_lawn feat gru              one model
#     sbatch --array=0-7 slurm/validation.sh rural_lawn           the 8 models, one node each (same order as tuning.sh)
#     sbatch slurm/validation.sh rural_lawn                       all the models of the scenario on one node
#     sbatch slurm/validation.sh rural_lawn supervised            the supervised reference, only the cross validation
# The same command again goes on after a stop (a fold resumes from its last save), so with 1 day per job use a chain:
#     bash slurm/chain.sh 3 slurm/validation.sh rural_lawn feat gru
# It starts only if the tuning of the study is complete (tuning.py --done), otherwise it stops with an error, so it can
# wait in the queue after the last link of the tuning (CHAIN_AFTER in slurm/chain.sh).
set -euo pipefail
source slurm/env.sh
SC=${1:?scenario}
WHICH=(--best --scenario "$SC")
if [ "${2:-}" = supervised ]; then
  python -m src.charting.common.tuning --scenario "$SC" --supervised --done
  python -m src.charting.common.crossval "${WHICH[@]}" --supervised
  exit
fi
if [ $# -ge 3 ]; then
  WHICH+=(--model "$2_$3")
elif [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then
  ALL=(feat_gru feat_mlp feat_lstm feat_tf csi_gru csi_mlp csi_lstm csi_tf)
  WHICH+=(--model "${ALL[$SLURM_ARRAY_TASK_ID]}")
fi
if [ $# -ge 3 ]; then CHECK=("$2_$3")
elif [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then CHECK=("${ALL[$SLURM_ARRAY_TASK_ID]}")
else CHECK=(feat_gru feat_mlp feat_lstm feat_tf csi_gru csi_mlp csi_lstm csi_tf); fi
for M in "${CHECK[@]}"; do
  python -m src.charting.common.tuning --scenario "$SC" --pipeline "${M%_*}" --head "${M#*_}" --done
done
echo "${WHICH[@]}"
python -m src.charting.common.calib_tuning "${WHICH[@]}"
python -m src.charting.common.crossval "${WHICH[@]}"
