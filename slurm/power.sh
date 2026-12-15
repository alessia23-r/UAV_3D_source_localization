#!/bin/bash
#SBATCH --job-name=power
#SBATCH --partition=intel-h100
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --time=1-00:00:00
#SBATCH --output=results/logs/slurm_%x_%j.out
# Study of the transmit power (src/charting/common/power.py), after slurm/receiver.sh of the
# scenario: received files at every power of SWEEP in power.py, MUSIC4 on the val sources at the same powers, then the
# networks.
#     sbatch slurm/power.sh plain_lawn                 feat gru (the default)
#     sbatch slurm/power.sh plain_lawn csi tf
#     sbatch slurm/power.sh plain_lawn feat gru --root old/preliminary/results/power     the preliminary trial
# What is already done is skipped.
set -euo pipefail
source slurm/env.sh
SC=${1:-plain_lawn}; PIPE=${2:-feat}; HEAD=${3:-gru}
N=${SLURM_CPUS_PER_TASK:-8}
SWEEP=$(python -c "from src.charting.common.power import SWEEP; print(*[f'{p:g}' for p in SWEEP])")
for P in $SWEEP; do
  [ -f "data/received/${SC}_N1_P${P}.npz" ] || python -m src.receiver.make_received "$SC" --p-tx "$P" --workers "$N"
done
for P in $SWEEP; do
  T=$([ "$P" = 20 ] || echo "_P$P")
  [ -f "results/music/${SC}${T}_val.npz" ] || python -m src.music.run "$SC" --set val --p-tx "$P" --workers "$N"
done
python -m src.charting.common.power --scenario "$SC" --pipeline "$PIPE" --head "$HEAD" "${@:4}"
echo "$(date '+%F %T')  end"
