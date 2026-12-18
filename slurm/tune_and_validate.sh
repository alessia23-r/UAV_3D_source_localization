#!/bin/bash
# The whole tuning of experiments/tuning.json and the validation of every study after it, all in the queue at once
# (for the holidays: no login from 23 December 16:00 to 4 January 10:00). From the root of the repo:
#     bash slurm/tune_and_validate.sh 12 4
# 12 links of tuning per study (slurm/chain.sh); the validation of the study (4 links) waits for the last of them. A study
# that is complete cancels its links still waiting (slurm/tuning.sh), so its validation starts at once, and validation.sh
# stops with an error if the study is not complete. All the job ids in one file, results/logs/pipeline_<date>.txt.
set -euo pipefail
NT=${1:?links of tuning per study}
NV=${2:?links of validation per study}
[ -d src ] || { echo "launch from the root of the repo"; exit 1; }
mkdir -p results/logs
export CHAIN_LIST=$PWD/results/logs/pipeline_$(date +%Y%m%d_%H%M%S).txt
for SC in $(python -c "import json; print(' '.join(json.load(open('experiments/tuning.json'))['waypoints']))"); do
  for PH in "feat gru" "feat mlp" "feat lstm" "feat tf" "csi gru" "csi mlp" "csi lstm" "csi tf"; do
    bash slurm/chain.sh "$NT" slurm/tuning.sh $SC $PH > /dev/null
    last=$(grep " slurm/tuning.sh $SC $PH link $NT/$NT$" "$CHAIN_LIST" | tail -1 | cut -d' ' -f1)
    CHAIN_AFTER=$last bash slurm/chain.sh "$NV" slurm/validation.sh $SC $PH > /dev/null
    echo "$SC $PH: tuning ending with $last, then validation"
  done
done
echo "$(wc -l < "$CHAIN_LIST") jobs -> $CHAIN_LIST"
