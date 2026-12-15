#!/bin/bash
#SBATCH --job-name=final
#SBATCH --partition=intel-h100
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=1-00:00:00
#SBATCH --output=results/logs/slurm_%x_%j.out
# Final models of a scene on the test sources, after the choice of the architecture (python -m src.charting.common.choice --approve <model>) (a network per GPU):
#     sbatch slurm/final.sh rural                       the chosen model on every trajectory
#     sbatch slurm/final.sh rural --all-models          also the other models on the serpentine of the tuning
#     sbatch slurm/final.sh rural --all-models --supervised           also the supervised reference on every trajectory
# The same command again goes on after a stop (a network resumes from its last save), so with 1 day per job use a chain:
#     bash slurm/chain.sh 3 slurm/final.sh rural --all-models --supervised
set -euo pipefail
source slurm/env.sh
python -m src.charting.common.final --scene "${1:?scene}" "${@:2}"
