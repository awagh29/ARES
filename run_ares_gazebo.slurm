#!/usr/bin/env bash
# Shared worker; the two campaign launchers supply array size, paths and resources.
#SBATCH --job-name=ares_gazebo
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --signal=B:USR1@180
#SBATCH --output=slurm-%x-%A_%a.out
#SBATCH --error=slurm-%x-%A_%a.err
set -euo pipefail
if [[ $# != 3 ]]; then
  echo 'Use gazebo_test_pipeline/carc/run_single_uav.sh or run_swarm.sh to prepare and submit.' >&2
  exit 2
fi
plan=$1
repo=$2
python=$3
if type module >/dev/null 2>&1; then
  module purge
  module load "${ARES_APPTAINER_MODULE:-apptainer/1.5.5}"
  if [[ ${ARES_MATLAB_MODULE:-matlab/2025b} != none ]]; then
    module load "${ARES_MATLAB_MODULE:-matlab/2025b}"
  fi
fi
# Slurm B:USR1 targets this shell. Forward it to the driver and wait for its
# bounded cleanup rather than abandoning children or overwriting partial runs.
driver_pid=''
trap 'if [[ -n $driver_pid ]]; then kill -USR1 "$driver_pid" 2>/dev/null || true; fi' USR1 TERM INT
"$python" "$repo/gazebo_test_pipeline/carc/run_task.py" "$plan" \
  --task-id "${SLURM_ARRAY_TASK_ID:-0}" &
driver_pid=$!
code=0
while true; do
  wait "$driver_pid" && code=0 || code=$?
  if ! kill -0 "$driver_pid" 2>/dev/null; then break; fi
done
exit "$code"
