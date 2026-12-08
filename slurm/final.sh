#!/bin/bash
#SBATCH --job-name=final
#SBATCH --partition=intel-h100
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=7-00:00:00
#SBATCH --output=results/logs/slurm_%x_%j.out
# Final models of a scene on the test sources, after the cross validation of all its models (a network per GPU):
#     sbatch slurm/final.sh rural                       the chosen model on every trajectory
#     sbatch slurm/final.sh rural --all-models          also the other models on the serpentine of the tuning
# The same command again goes on after a stop.
set -euo pipefail
source slurm/env.sh
python -m src.charting.common.final --scene "${1:?scene}" "${@:2}"
