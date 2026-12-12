#!/usr/bin/env bash
# Whole pipeline of one or more scenarios, from the raw data to MUSIC4 and the charting experiments.
# Every step is skipped when its output is already there (delete the file, or use the --force of the step, to redo it).
#   1 scene + sources + layout     scenes/<scene>/, scenes/<scene>/layouts/<trajectory>.npz   (src/scene/layout.py)
#   2 ray tracing                  data/datasets/<scenario>.npz                               (src/dataset/generate.py)
#   3 receiver                     data/received/<scenario>_N1_P20.npz                        (src/receiver/make_received.py)
#   4 MUSIC4 on val and test       results/music/<scenario>_<set>.npz                         (src/music/run.py)
#   5 charting experiments         results/charting/<scenario>/...                            (src/charting/common/queue.py)
# Usage:  ./run_all.sh plain_circle [rural_circle ...] [-- <experiment files>]     (e.g. the screening ones in old/experiments/)
# Step 5 runs only the experiment files given after --, on the scenarios listed in each file.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p results/logs
SC=(); EXP=(); seen=0
for a in "$@"; do if [ "$a" = "--" ]; then seen=1; elif [ $seen = 0 ]; then SC+=("$a"); else EXP+=("$a"); fi; done
for sc in "${SC[@]}"; do
  echo "== $sc"
  python -m src.scene.layout "$sc"
  [ -f "data/datasets/$sc.npz" ] || python -m src.dataset.generate "$sc" 2>&1 | tee "results/logs/dataset_$sc.log"
  [ -f "data/received/${sc}_N1_P20.npz" ] || python -m src.receiver.make_received "$sc" 2>&1 | tee "results/logs/received_$sc.log"
  for s in val test; do
    [ -f "results/music/${sc}_$s.npz" ] || python -m src.music.run "$sc" --set "$s" 2>&1 | tee "results/logs/music_${sc}_$s.log"
  done
done
for e in "${EXP[@]}"; do
  python -m src.charting.common.queue "$e" 2>&1 | tee -a "results/logs/queue_$(basename "$e" .json).log"
done
