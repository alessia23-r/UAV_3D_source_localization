#!/bin/bash
#SBATCH --job-name=nodecheck
#SBATCH --partition=intel-h100
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --exclusive
#SBATCH --time=00:10:00
#SBATCH --output=results/logs/nodecheck_%j.out
# Test of a node excluded by slurm/env.sh (GPUs not working): queued by slurm/nodes.sh on that node, NODECHECK_AFTER
# seconds later. If the 4 GPUs work, the node goes back to every waiting job; otherwise a new test comes 2 hours later,
# as long as I have jobs waiting. By hand: bash slurm/nodes.sh retest gpu35 0
set -euo pipefail
export NODECHECK=1
source slurm/env.sh
HOST=${1:?node}
if nodes_probe; then
  echo "$(date '+%F %T')  $HOST: the 4 GPUs work, back in use"
  nodes_include "$HOST"
elif [ -n "$(nodes_pending)" ]; then
  echo "$(date '+%F %T')  $HOST: GPUs still not working, a new test later"
  nodes_retest "$HOST"
else
  echo "$(date '+%F %T')  $HOST: GPUs still not working, no waiting job: no new test"
fi
