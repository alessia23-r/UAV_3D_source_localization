#!/bin/bash
#SBATCH --job-name=knn
#SBATCH --partition=intel-h100
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --time=1-00:00:00
#SBATCH --output=results/logs/slurm_%x_%j.out
# kNN fingerprinting (src/charting/common/knn.py) on every flight of a scene, fingerprints csi and feat.
#     sbatch slurm/knn.sh plain              val sources: k = 5, plus the grid of k for every share of known sources
#     sbatch slurm/knn.sh plain --test       test sources, with k = 5 and with the k chosen on the val sources (after the final models)
# What is already done is skipped. 1 day: QOS normal (above 1 day the QOS long, full on CARA).
set -euo pipefail
source slurm/env.sh
python -m src.charting.common.knn --scene "${1:-plain}" "${@:2}"
echo "$(date '+%F %T')  end"
