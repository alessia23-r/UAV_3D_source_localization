#!/bin/bash
# Nodes whose GPUs do not work (CUDA unknown error at the start of a job, seen on intel-h100 from 20 December 2026 after
# the Image v36: gpu15, 16, 20, 35, 40 and the nodes just back in service, which work again some time later).
# Sourced by slurm/env.sh and slurm/nodecheck.sh; also by hand from the root of the repo:
#     bash slurm/nodes.sh probe                 do the GPUs of this job work? (exit 0 yes)
#     bash slurm/nodes.sh exclude gpu35         no waiting job of mine on gpu35, and a retest in NODECHECK_AFTER seconds
#     bash slurm/nodes.sh include gpu35         gpu35 back for every waiting job
#     bash slurm/nodes.sh retest gpu35 [s]      a test of gpu35 (slurm/nodecheck.sh) in s seconds (default 7200)
#     bash slurm/nodes.sh list                  excluded nodes of the waiting jobs, and the tests in the queue
# Every exclusion goes to results/logs/bad_nodes.txt. Jobs that ask for one node (-w, as the tests) are never touched.

# Does every GPU of this job work? A tiny operation on each of them in a new process with a time limit. A full GPU
# ("out of memory", busy with a training) counts as working: only a GPU that CUDA cannot reach is broken.
GPU_PROBE=${GPU_PROBE:-}
NODES_LOG=${NODES_LOG:-results/logs/bad_nodes.txt}
nodes_probe() {
  if [ -n "$GPU_PROBE" ]; then $GPU_PROBE; return $?; fi
  local want
  want=$(echo "${CUDA_VISIBLE_DEVICES:-}" | tr ',' '\n' | grep -c .)
  timeout "${GPU_PROBE_TIMEOUT:-180}" python -c "
import sys, torch
want = int(sys.argv[1])
if not torch.cuda.is_available() or torch.cuda.device_count() < want:
    sys.exit(f'CUDA sees {torch.cuda.device_count() if torch.cuda.is_available() else 0} GPUs of {want}')
for i in range(torch.cuda.device_count()):
    try:
        torch.ones(1, device=f'cuda:{i}').add_(1).item()
    except RuntimeError as e:
        if 'out of memory' not in str(e):
            sys.exit(f'GPU {i}: {e}')
" "$want"
}

# Pending jobs of mine as "id|excluded nodes", without those that ask for given nodes (%n: -w). With "ready", only those
# that can start now: not waiting for another job, or waiting for this one (the next link of its chain). The others
# start later, and if the node is still broken then, their own check excludes it again: so an exclusion changes about
# ten jobs and takes seconds (scontrol update takes one job per call on CARA; a thousand calls took an hour).
nodes_pending() {
  squeue -u "$USER" -h -t PD -o "%i|%x|%n|%r|%E" | awk -F'|' -v mode="${1:-all}" -v job="${SLURM_JOB_ID:-none}" '
    $3 != "" && $3 != "(null)" { next }
    mode == "ready" && $4 == "Dependency" && $5 !~ (":" job "([^0-9]|$)") { next }
    { print $1 "|" $2 }'
}

# The same ExcNodeList for a list of jobs, 50 per call (one call per job if the list form is refused).
nodes_update() {
  local list=$1; shift
  local ids=("$@") i chunk
  for (( i = 0; i < ${#ids[@]}; i += 50 )); do
    chunk=$(IFS=,; echo "${ids[*]:i:50}")
    scontrol update jobid="$chunk" ExcNodeList="$list" 2>/dev/null && continue
    for id in ${chunk//,/ }; do scontrol update jobid="$id" ExcNodeList="$list" || true; done
  done
}

# Add (+) or remove (-) one node in the ExcNodeList of every pending job: the jobs with the same list together.
nodes_hosts() { [ "$1" = none ] || scontrol show hostnames "$1" 2>/dev/null || true; }
nodes_change() {
  local sign=$1 host=$2 cur new old
  local -A groups=()
  while IFS='|' read -r id cur; do
    [ -n "$id" ] || continue
    case $cur in ""|"(null)") cur=none ;; esac
    groups[$cur]+="$id "
  done < <(nodes_pending "$( [ "$sign" = + ] && echo ready || echo all)")
  for cur in "${!groups[@]}"; do
    old=$(nodes_hosts "$cur" | sort -u | paste -sd,)
    if [ "$sign" = + ]; then
      new=$( { nodes_hosts "$cur"; echo "$host"; } | sort -u | paste -sd,)
    else
      new=$(nodes_hosts "$cur" | { grep -vx "$host" || true; } | sort -u | paste -sd,)
    fi
    [ "$new" = "$old" ] && continue
    # shellcheck disable=SC2086
    nodes_update "$new" ${groups[$cur]}
  done
}

nodes_retest() {
  local host=$1 after=${2:-}
  after=${after:-${NODECHECK_AFTER:-7200}}
  local queued
  queued=$(squeue -u "$USER" -h -t PD -n nodecheck -o "%n" 2>/dev/null | tr ',' '\n') || true
  if grep -qx "$host" <<< "$queued"; then return 0; fi                # one test per node in the queue
  # from inside a job: without its SLURM_* and CUDA variables, which sbatch would pass on to the test
  env $(env | grep -oE '^(SLURM|SBATCH|SRUN|CUDA_VISIBLE)[A-Z_]*' | sed 's/^/-u /') \
  sbatch --parsable -J nodecheck -p intel-h100 -w "$host" --begin="now+$after" \
         -o "results/logs/nodecheck_${host}_%j.out" slurm/nodecheck.sh "$host" >/dev/null
}

nodes_exclude() {
  local host=$1 why=${2:-by hand}
  mkdir -p "$(dirname "$NODES_LOG")"
  echo "$(date '+%F %T')  $host excluded ($why) job ${SLURM_JOB_ID:-none}" >> "$NODES_LOG"
  nodes_change + "$host"
  nodes_retest "$host" || echo "no retest of $host could be queued: bash slurm/nodes.sh retest $host"
}

nodes_include() {
  local host=$1
  mkdir -p "$(dirname "$NODES_LOG")"
  echo "$(date '+%F %T')  $host back in use" >> "$NODES_LOG"
  nodes_change - "$host"
}

if [ "${BASH_SOURCE[0]}" = "$0" ]; then                               # run by hand, not sourced
  set -euo pipefail
  [ -d src ] || { echo "launch from the root of the repo"; exit 1; }
  case "${1:-}" in
    probe)   nodes_probe ;;
    exclude) for h in "${@:2}"; do nodes_exclude "$h"; done ;;
    include) for h in "${@:2}"; do nodes_include "$h"; done ;;
    retest)  nodes_retest "${2:?node}" "${3:-}" ;;
    list)    squeue -u "$USER" -h -t PD -o "%x" | sort | uniq -c
             squeue -u "$USER" -h -n nodecheck -o "%i %n %T %S" ;;
    *)       echo "use: bash slurm/nodes.sh probe | exclude <node>... | include <node>... | retest <node> [s] | list"; exit 1 ;;
  esac
fi
