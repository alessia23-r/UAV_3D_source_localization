#!/bin/bash
#SBATCH --job-name=final
#SBATCH --partition=intel-h100
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=1-00:00:00
#SBATCH --output=results/logs/slurm_%x_%j.out
# Every model of a scene on every trajectory (src/charting/common/final.py, a network per GPU):
#     sbatch slurm/final.sh rural --all-models --val    the 8 models, errors on the val sources (before the choice)
#     sbatch slurm/final.sh rural --all-models          the 8 models, errors on the test sources (can run before the choice)
#     sbatch slurm/final.sh rural                       the chosen model (choice.py --approve), test sources
#     sbatch slurm/final.sh rural --supervised          also the supervised reference on every trajectory (after the choice)
# --all-models waits for the calibration network of every model (validation.sh).
# The same command again goes on after a stop (a network resumes from its last save), so with 1 day per job use a chain:
#     bash slurm/chain.sh 3 slurm/final.sh rural --all-models --val
# Several nodes at once on one scene: --part k --parts n in n chains, each with its own networks (never the same one):
#     for k in 0 1 2 3; do bash slurm/chain.sh 6 slurm/final.sh urbandlr --all-models --val --part $k --parts 4; done
# Never a chain without --part next to chains with it on the same scene and sources: they would train the same networks.
set -euo pipefail
source slurm/env.sh
python -m src.charting.common.final --scene "${1:?scene}" "${@:2}"
