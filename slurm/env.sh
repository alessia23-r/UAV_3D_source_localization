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

# GPUs of the node (seen from 20 December 2026: nodes of intel-h100 where CUDA does not start, "CUDA unknown error", and a
# job that waits there a whole day doing nothing; often a node just back in service, which works again some time later).
# A job with GPUs tests them first (GPU_TRIES times, GPU_WAIT seconds apart). If they do not work, the node is excluded
# for my waiting jobs, a test of the node is queued for 2 hours later (slurm/nodecheck.sh: back in use when it works),
# and the job ends at once: the next link of its chain goes on elsewhere. During the job the GPUs are tested again every
# GPU_WATCH_EVERY seconds (after GPU_WATCH_FIRST): two failures in a row do the same, after stopping every process.
source slurm/nodes.sh
if [ -n "${SLURM_JOB_ID:-}" ] && [ -n "${CUDA_VISIBLE_DEVICES:-}" ] && [ -z "${NODECHECK:-}" ] && [ "${GPU_CHECK:-1}" = 1 ]; then
  HOST=${SLURMD_NODENAME:-$(hostname -s)}
  GPU_OK=0
  for TRY in $(seq 1 "${GPU_TRIES:-3}"); do
    if WHY=$(nodes_probe 2>&1); then GPU_OK=1; break; fi
    echo "$(date '+%F %T')  GPU check $TRY/${GPU_TRIES:-3} failed on $HOST: $(echo "$WHY" | tail -n 1)"
    [ "$TRY" -lt "${GPU_TRIES:-3}" ] && sleep "${GPU_WAIT:-120}"
  done
  if [ "$GPU_OK" = 0 ]; then
    echo "$(date '+%F %T')  GPUs of $HOST not working: node excluded for the waiting jobs, this job ends (the next link goes on elsewhere)"
    nodes_exclude "$HOST" "GPUs not working at the start" || true
    exit 3
  fi
  echo "GPU check ok on $HOST"
  ( trap '' TERM
    FAILS=0
    sleep "${GPU_WATCH_FIRST:-1800}"
    while true; do
      if nodes_probe > /dev/null 2>&1; then FAILS=0; else
        FAILS=$(( FAILS + 1 ))
        echo "$(date '+%F %T')  GPU check failed during the job on $HOST ($FAILS/2)"
      fi
      if [ "$FAILS" -ge 2 ]; then
        echo "$(date '+%F %T')  GPUs of $HOST lost: node excluded, every process stopped (the next link goes on from the last save)"
        nodes_exclude "$HOST" "GPUs lost during the job" || true
        kill -TERM 0
        sleep 120
        kill -KILL 0
      fi
      sleep "${GPU_WATCH_EVERY:-600}"
    done ) &
fi
