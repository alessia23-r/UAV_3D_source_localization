# Common part of the jobs: repo root, python environment, folder of the logs.
cd "${SLURM_SUBMIT_DIR:-$PWD}"
[ -d src ] || { echo "launch the job from the root of the repo"; exit 1; }
source .venv/bin/activate
export PYTHONUNBUFFERED=1
mkdir -p results/logs
echo "$(date '+%F %T')  $(hostname)  job ${SLURM_JOB_ID:-none}  commit $(git rev-parse --short HEAD)"

# Stop every process of the job STOP_MARGIN seconds (15 minutes) before its time limit, SIGTERM and 2 minutes later
# SIGKILL. When Slurm itself has to kill processes still busy on the GPU or on the disk at the limit, it can fail and take
# the node out of service ("Kill task failed": 6 nodes of intel-h100 drained on 16 December, all at the end of a one day
# link of the tuning). A training saves every 30 minutes (written whole, os.replace) and the next link goes on from there.
seconds() {                                                           # D-HH:MM:SS, HH:MM:SS or MM:SS -> seconds
  local t=$1 d=0 s=0 x
  [[ $t == *-* ]] && { d=${t%%-*}; t=${t#*-}; }
  IFS=: read -ra parts <<< "$t"
  for x in "${parts[@]}"; do s=$(( s * 60 + 10#$x )); done
  echo $(( d * 86400 + s ))
}
if [ -n "${SLURM_JOB_ID:-}" ] && LEFT=$(squeue -h -j "$SLURM_JOB_ID" -o %L 2>/dev/null) && [[ $LEFT =~ ^[0-9:-]+$ ]]; then
  STOP=$(( $(seconds "$LEFT") - ${STOP_MARGIN:-900} ))
  if [ "$STOP" -gt 0 ]; then
    ( trap '' TERM
      sleep "$STOP"
      echo "$(date '+%F %T')  stopping the job ${STOP_MARGIN:-900} s before its time limit (the next link goes on)"
      kill -TERM 0
      sleep 120
      kill -KILL 0 ) &
    echo "stop at $(date -d "+$STOP seconds" '+%F %T'), ${STOP_MARGIN:-900} s before the time limit"
  fi
fi
