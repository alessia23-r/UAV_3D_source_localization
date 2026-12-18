#!/bin/bash
# The same job N times in a chain, each link after the end of the previous one (afterany: also after the time limit
# or an error), for work longer than one job: the holidays (CARA without login from 23 December 16:00 to
# 4 January 10:00; jobs already submitted, waiting ones too, run as usual). The work must go on by itself when the
# same command is launched again (tuning.sh, validation.sh): a link that finds it done ends at once.
# Not --array with aftercorr: that dependency waits for a success, and a time limit is not one.
# From the root of the repo:
#     bash slurm/chain.sh 3 slurm/tuning.sh rural_lawn feat gru       one study, 3 links
#     bash slurm/chain.sh 3 slurm/tuning.sh all                       the 24 studies of experiments/tuning.json
#     bash slurm/chain.sh 2 slurm/validation.sh all                   the same for the validation
# CHAIN_AFTER=<job id>: the first link waits for that job too (afterany), e.g. the validation of a study after the last
# link of its tuning:
#     CHAIN_AFTER=800676 bash slurm/chain.sh 3 slurm/validation.sh plain_lawn feat gru
# The job ids go to results/logs/chain_<date>.txt (scancel them all: scancel $(cut -d' ' -f1 that file)).
set -euo pipefail
N=${1:?number of links}; shift
SCRIPT=${1:?slurm script}; shift
[ -d src ] && [ -f "$SCRIPT" ] || { echo "launch from the root of the repo, with an existing script"; exit 1; }
mkdir -p results/logs
LIST=${CHAIN_LIST:-results/logs/chain_$(date +%Y%m%d_%H%M%S).txt}
case $LIST in /*) ;; *) LIST=$PWD/$LIST ;; esac
export CHAIN_FILE=$LIST                                               # the jobs see it (tuning.sh cancels its own links)

chain() {
  local prev="${CHAIN_AFTER:-}" id i
  for i in $(seq 1 "$N"); do
    id=$(sbatch --parsable ${prev:+--dependency=afterany:$prev} "$SCRIPT" "$@")
    id=${id%%;*}
    echo "$id $SCRIPT $* link $i/$N" | tee -a "$LIST"
    prev=$id
  done
}

if [ "${1:-}" = all ]; then
  for SC in $(python -c "import json; print(' '.join(json.load(open('experiments/tuning.json'))['waypoints']))"); do
    for PH in "feat gru" "feat mlp" "feat lstm" "feat tf" "csi gru" "csi mlp" "csi lstm" "csi tf"; do
      chain "$SC" $PH
    done
  done
else
  chain "$@"
fi
echo "-> $LIST"
