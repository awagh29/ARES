#!/usr/bin/env python3
"""Check the installed runtime, frozen model and MATLAB discovery without starting a flight."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ares_gz.matlab_bridge import find_matlab
from ares_gz.model_artifact import resolve_model
from ares_gz.scenarios import load_matrix


def main() -> int:
    checks = {}
    for executable in ("ros2", "gz", "ffmpeg", "wslpath"):
        checks[executable] = shutil.which(executable)
    checks["ros_distro"] = os.environ.get("ROS_DISTRO")
    checks["ros_middleware"] = os.environ.get("RMW_IMPLEMENTATION")
    checks["cyclone_config"] = os.environ.get("CYCLONEDDS_URI")
    failures = []
    try:
        import rclpy
        from ros_gz_interfaces.srv import ControlWorld
        from ros_gz_interfaces.msg import Entity, EntityWrench
        checks["ros_interfaces"] = bool(rclpy and ControlWorld and Entity and EntityWrench)
    except ImportError as error:
        failures.append(f"ROS Python interfaces: {error}")
    try:
        checks["matlab"] = find_matlab()
    except RuntimeError as error:
        failures.append(str(error))
    try:
        settings = load_matrix().controller
        model, info = resolve_model(settings["model_path"], settings.get("model_sha256"))
        checks["model"] = model
        checks["model_sha256"] = info["resolved_sha256"]
    except (OSError, RuntimeError, ValueError) as error:
        failures.append(f"Frozen model: {error}")
    if checks["gz"]:
        result = subprocess.run(["gz", "sim", "--versions"], capture_output=True, text=True, timeout=30)
        checks["gazebo_version"] = result.stdout.strip() or result.stderr.strip()
        if result.returncode:
            failures.append("Gazebo version command failed; source scripts/ares_env.sh.")
    for executable in ("ros2", "gz", "ffmpeg"):
        if not checks[executable]:
            failures.append(f"Missing {executable}")
    checks["failures"] = failures
    checks["ready"] = not failures
    print(json.dumps(checks, indent=2))
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
