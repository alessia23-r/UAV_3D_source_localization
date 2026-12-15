#!/bin/bash
#SBATCH --job-name=receiver
#SBATCH --partition=rome
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=2-00:00:00
#SBATCH --output=results/logs/slurm_%x_%j.out
# After the ray tracing, only processors: all the links are there (generate --collect), receiver, MUSIC4 on val and test
# with every waypoint, with the named subsets, lawn40x40 and the ablation thin<k> (lawn only), input files of the tuning
# (if experiments/tuning.json has its waypoints).
#     sbatch slurm/receiver.sh rural_lawn
#     sbatch --dependency=afterok:<job of the ray tracing> slurm/receiver.sh rural_lawn      starts when that one is over
# What is already done is skipped.
set -euo pipefail
source slurm/env.sh
SC=${1:?scenario}
N=${SLURM_CPUS_ON_NODE:-8}
N=$(( N > 64 ? 64 : N ))
[ -f "data/datasets/$SC.npz" ] || python -m src.dataset.generate "$SC" --collect
[ -f "data/received/${SC}_N1_P20.npz" ] || python -m src.receiver.make_received "$SC" --workers "$N"
SUB=$(python -c "
import numpy as np, sys
from src.scene.layout import make
print(*[k for k in np.load(make(sys.argv[1])).files if k not in ('sources', 'heights', 'waypoints')])" "$SC" | tail -n 1)
[[ $SC == *_lawn || $SC == *_lawn100 ]] && SUB="$SUB lawn40x40"                                    # lawn100: same nodes and subsets as lawn, at 100 m
[[ $SC == *_lawn ]] && SUB="$SUB $(python -c "
import numpy as np, sys
from src.common.waypoints import thin_levels
from src.scene.layout import make
print(*thin_levels(np.load(make(sys.argv[1]))['waypoints']))" "$SC" | tail -n 1)"                                  # ablation on the number of waypoints
SUB="$SUB $(python -c "
import json, sys
print(json.load(open('experiments/tuning.json'))['waypoints'].get(sys.argv[1], ''))" "$SC")"                       # waypoints of the tuning too
for S in val test; do
  [ -f "results/music/${SC}_$S.npz" ] || python -m src.music.run "$SC" --set "$S" --workers "$N"
  for W in $SUB; do
    [ -f "results/music/${SC}_${S}_$W.npz" ] || python -m src.music.run "$SC" --set "$S" --waypoints "$W" --workers "$N"
  done
done
if python -c "import json, sys; sys.exit(sys.argv[1] not in json.load(open('experiments/tuning.json'))['waypoints'])" "$SC"; then
  python -m src.charting.common.tuning --scenario "$SC" --inputs
else
  echo "$SC: no waypoints in experiments/tuning.json, no input files"
fi
echo "$(date '+%F %T')  end"
