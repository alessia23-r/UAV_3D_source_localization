# Common part of the jobs: repo root, python environment, folder of the logs.
cd "${SLURM_SUBMIT_DIR:-$PWD}"
[ -d src ] || { echo "launch the job from the root of the repo"; exit 1; }
source .venv/bin/activate
export PYTHONUNBUFFERED=1
mkdir -p results/logs
echo "$(date '+%F %T')  $(hostname)  job ${SLURM_JOB_ID:-none}  commit $(git rev-parse --short HEAD)"
