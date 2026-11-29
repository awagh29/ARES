#!/usr/bin/env python3
"""CI: actual Gazebo calibration plus tiny synthetic replay fixtures (no model/license).

The MP4 fixtures exercise rendering, encoding and PASS/FAIL archiving only;
their trajectories/scores are synthetic, not evidence of controller performance.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

from campaign import write_json
from videos import archive, render_all


def fixtures(root):
    fields = ["time_s", "n", "e", "d", "yaw", "pitch", "roll", "lidar_available", "wind_n", "wind_e",
              "clearance_m", "hub_mode", "task_kind"]
    rows = [[0, 0, 0, -7, 0, 0, 0, 1, 0, 0, 8, "NOMINAL", "explore"],
            [.2, .1, .1, -7, 0, 0, 0, 1, 0, 0, 8, "NOMINAL", "explore"]]
    def control(path, shift=0):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(fields)
            for row in rows:
                r = list(row)
                r[2] += shift
                writer.writerow(r)
    for kind in ("single", "swarm"):
        run = root / kind
        run.mkdir(parents=True)
        passed = kind == "single"
        summary = dict(schema="ares-gz-summary-v2" if passed else "ares-gz-swarm-summary-v1",
            run_id="ci-synthetic-" + kind, scenario="S0_baseline", seed=513, mission_success=passed,
            termination_reason="synthetic replay fixture", minimum_clearance_m=8, final_goal_error_m=0,
            min_pairwise_distance_m=6, separation_required_m=3, coverage=0, victims_confirmed=0, victims_total=0,
            hub=dict(victims=[]), drones={})
        manifest = dict(options=dict(GoalState=[.1, .1, -7, 0, 0, 0]), victims=[], drones=[
            dict(id=f"UAV{k+1}", north=0, east=6*k, slot=[1, 6*k]) for k in range(3)])
        write_json(run / "summary.json", summary)
        write_json(run / "manifest.json", manifest)
        if passed:
            control(run / "control.csv")
        else:
            for k in range(3):
                control(run / "drones" / f"UAV{k+1}" / "control.csv", shift=6*k)
    return root


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--skip-calibration", action="store_true", help="debug replay only")
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    os.environ.update(ARES_GZ_RESULTS_ROOT=str(root), ARES_GZ_CALIBRATION_FILE=str(root / "calibration.json"),
                      ARES_GZ_HEADLESS_RENDERING="0", ARES_ROS_DOMAIN="79", LIBGL_ALWAYS_SOFTWARE="1")
    pipeline = Path(__file__).resolve().parents[1]
    os.environ["CYCLONEDDS_URI"] = "file://" + str(pipeline / "config/cyclonedds_local.xml")
    os.environ["PYTHONPATH"] = str(pipeline) + os.pathsep + os.environ.get("PYTHONPATH", "")
    sys.path.insert(0, str(pipeline))
    (root / "render_tmp").mkdir(exist_ok=True)
    os.environ["TMPDIR"] = str(root / "render_tmp")
    if not args.skip_calibration:
        subprocess.run([sys.executable, "scripts/diagnose.py", "--no-headless-rendering"], check=True)
        assert json.loads((root / "calibration.json").read_text())["all_checks_passed"]
    data = fixtures(root / "fixtures")
    render_all(data)
    outputs = archive(data, root / "sim_results", "ci-synthetic")
    assert len(outputs) == 4
    assert {Path(v["destination"]).parent.name for v in outputs} == {"PASSED", "FAILED"}
    prefix = "" if args.skip_calibration else "Gazebo calibration, "
    print("PASS: " + prefix + "both replay types, four playable MP4s and PASS/FAIL archiving")


if __name__ == "__main__":
    main()
