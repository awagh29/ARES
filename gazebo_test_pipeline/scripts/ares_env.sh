#!/usr/bin/env bash
# Source this file in each WSL terminal; does not modify the user's shell profile.
_ares_pipeline=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
if [[ ! -f /opt/ros/jazzy/setup.bash ]]; then
  echo 'ROS 2 Jazzy is missing. Run scripts/setup_windows.ps1 from PowerShell.' >&2
  return 2 2>/dev/null || exit 2
fi
source /opt/ros/jazzy/setup.bash
export RMW_IMPLEMENTATION="${ARES_RMW_IMPLEMENTATION:-rmw_cyclonedds_cpp}"
export CYCLONEDDS_URI="${CYCLONEDDS_URI:-file://${_ares_pipeline}/config/cyclonedds_local.xml}"
export PYTHONPATH="${_ares_pipeline}${PYTHONPATH:+:$PYTHONPATH}"
cd -- "$_ares_pipeline"
unset _ares_pipeline
