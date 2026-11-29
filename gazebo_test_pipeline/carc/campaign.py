#!/usr/bin/env python3
"""Prepare immutable experiment inputs and submit a bounded CARC Slurm array.

One array element = one scenario/guidance pair; seeds, starts and selected
radio profiles run sequentially within it. No ROS or MATLAB runs on login nodes.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import uuid

import yaml

REPO = Path(__file__).resolve().parents[2]
GUIDANCE = ("planner", "governor", "vfh")


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def select_scenarios(data, wanted):
    selected = []
    for key in wanted or [s["id"] for s in data["scenarios"]]:
        matches = [s for s in data["scenarios"] if s["id"] == key]
        matches = matches or [s for s in data["scenarios"] if s["id"].startswith(key)]
        if not matches:
            raise ValueError(f"Unknown scenario {key!r}")
        for item in matches:
            if item not in selected:
                selected.append(item)
    return selected


def parse_seeds(value):
    result = []
    for part in value.split(","):
        bounds = part.split("-")
        if len(bounds) == 2:
            low, high = map(int, bounds)
            if high < low:
                raise argparse.ArgumentTypeError("Seed range must be increasing")
            result.extend(range(low, high + 1))
        else:
            result.append(int(part))
    if not result or any(seed < 0 or seed > 2**32 - 1 for seed in result):
        raise argparse.ArgumentTypeError("Seeds must be nonnegative uint32 integers")
    return list(dict.fromkeys(result))


def task_matrix(kind, data, guidance=("planner",), scenarios=None, seeds=None, starts=None, comms=None):
    seeds = seeds if seeds is not None else data["seeds"]
    if not seeds:
        raise ValueError("At least one seed is required")
    if kind == "single":
        available = [s["id"] for s in data["starts"]]
        starts = starts or available
        if set(starts) - set(available):
            raise ValueError(f"Unknown starts: {set(starts) - set(available)}")
        radios = [None]
    else:
        if starts:
            raise ValueError("Swarm starts come from the three drone definitions, not --start")
        radios = comms or [data.get("comms", "nominal")]
        starts = []
    tasks = []
    for scenario, mode in itertools.product(select_scenarios(data, scenarios), dict.fromkeys(guidance)):
        if mode not in GUIDANCE:
            raise ValueError(f"Unsupported guidance {mode}")
        if not re.fullmatch(r"[A-Za-z0-9_-]+", scenario["id"]):
            raise ValueError("Scenario IDs must be simple directory names")
        cases = [dict(seed=int(seed), starts=list(starts), comms=radio)
                 for seed, radio in itertools.product(dict.fromkeys(seeds), dict.fromkeys(radios))]
        tasks.append(dict(id=len(tasks), kind=kind, scenario=scenario["id"], guidance=mode, cases=cases))
    return tasks


def snapshot(repo, destination, matrix):
    ignore = shutil.ignore_patterns("results", "__pycache__", "*.pyc", ".pytest_cache", ".git", "*.sif")
    for name in ("src", "gazebo_test_pipeline"):
        shutil.copytree(repo / name, destination / name, ignore=ignore)
    (destination / "scripts").mkdir()
    shutil.copy2(repo / "scripts" / "initializeSingleUav.m", destination / "scripts" / "initializeSingleUav.m")
    shutil.copy2(repo / "run_ares_gazebo.slurm", destination / "run_ares_gazebo.slurm")
    shutil.copy2(matrix, destination / "gazebo_test_pipeline" / "config" / "carc_selected.yaml")
    return {str(p.relative_to(destination)): sha256(p) for p in sorted(destination.rglob("*")) if p.is_file()}


def sbatch_command(plan, plan_path, python, args):
    resources = plan["resources"]
    root = Path(plan["directory"])
    command = ["sbatch", "--parsable", f"--job-name=ares_gz_{plan['kind']}",
               f"--array=0-{len(plan['tasks']) - 1}%{args.max_parallel}",
               f"--cpus-per-task={resources['cpus']}", f"--mem={resources['memory']}",
               f"--time={resources['time']}", f"--partition={args.partition}",
               f"--output={root}/slurm_logs/%x_%A_%a.out", f"--error={root}/slurm_logs/%x_%A_%a.err",
               f"--chdir={plan['snapshot']}"]
    if args.account:
        command.append(f"--account={args.account}")
    if args.gpus:
        command.append(f"--gres=gpu:{args.gpus}")
    command += [str(Path(plan["snapshot"]) / "run_ares_gazebo.slurm"), str(plan_path),
                plan["snapshot"], str(Path(python).resolve())]
    return command


def prepare(args):
    repo = REPO
    matrix = (args.matrix or repo / "gazebo_test_pipeline" / "config" /
              ("single_drone_scenarios.yaml" if args.kind == "single" else "swarm_scenarios.yaml")).resolve()
    data = yaml.safe_load(matrix.read_text())
    tasks = task_matrix(args.kind, data, args.guidance, args.scenario, args.seeds, args.start, args.comms)
    source_model = Path(args.model or data["controller"]["model_path"]).expanduser()
    if not source_model.is_absolute():
        source_model = repo / source_model
    expected = args.model_sha256 or (data["controller"].get("model_sha256") if not args.model else None)
    if source_model.suffix.lower() != ".mat" or not expected or not re.fullmatch("[0-9a-fA-F]{64}", expected):
        raise ValueError("CARC requires a frozen native .mat and its SHA-256 (--model-sha256 with --model)")
    if source_model.is_file() and sha256(source_model) != expected.lower():
        raise ValueError("Frozen model checksum mismatch")
    image = args.image.expanduser().resolve()
    if not args.dry_run and (not source_model.is_file() or not image.is_file()):
        raise ValueError("Copy the pinned native model and build the .sif first; --dry-run can preview without them")
    output = args.output_root.expanduser().resolve()
    for name in ("src", "gazebo_test_pipeline"):
        if output.is_relative_to(repo / name):
            raise ValueError("Place --output-root outside source directories to avoid recursive snapshots")
    if any(char in str(output) + str(image) for char in ",:\n"):
        raise ValueError("CARC paths must be POSIX paths without commas, colons or newlines")
    launch = output / (args.kind + "_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid.uuid4().hex[:8])
    launch.mkdir(parents=True)
    (launch / "slurm_logs").mkdir()
    frozen = launch / "source"
    hashes = snapshot(repo, frozen, matrix)
    model = launch / "artifact" / "model.mat"
    if source_model.is_file():
        model.parent.mkdir()
        shutil.copy2(source_model, model)
        if sha256(model) != expected.lower():
            raise ValueError("Model changed while snapshotting")
        export_manifest = source_model.parent / "export_manifest.json"
        if export_manifest.exists():
            shutil.copy2(export_manifest, model.parent / export_manifest.name)
    try:
        revision = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True,
                                           stderr=subprocess.DEVNULL).strip()
    except (subprocess.CalledProcessError, OSError):
        revision = None
    plan = dict(schema="ares-gz-carc-v1", kind=args.kind, directory=str(launch), snapshot=str(frozen),
                source_sha256=hashes, git_revision=revision, matrix=str(frozen / "gazebo_test_pipeline/config/carc_selected.yaml"),
                model=str(model), model_sha256=expected.lower(), image=str(image),
                image_sha256=sha256(image) if image.is_file() else None, tasks=tasks,
                renderer="software" if args.software_rendering else "nvidia", lidar_source=args.lidar_source,
                separation_filter="none", stop_time=args.stop_time,
                video_root=str(args.video_root.expanduser().resolve()),
                resources=dict(cpus=args.cpus or (8 if args.kind == "single" else 16),
                               memory=args.memory or ("32G" if args.kind == "single" else "64G"), time=args.time))
    plan_path = launch / "campaign.json"
    write_json(plan_path, plan)
    command = sbatch_command(plan, plan_path, sys.executable, args)
    write_json(launch / "submission.json", dict(command=command, submitted=False, dry_run=args.dry_run))
    runs = sum(len(t["cases"]) * (len(t["cases"][0]["starts"]) if args.kind == "single" else 1) for t in tasks)
    print(f"{len(tasks)} array tasks; {runs} missions; planner-only by default; CBF off.\nManifest: {plan_path}")
    print(shlex.join(command))
    if not args.dry_run:
        result = subprocess.run(command, check=True, capture_output=True, text=True)
        write_json(launch / "submission.json", dict(command=command, submitted=True, job_id=result.stdout.strip()))
        print(f"Submitted: {result.stdout.strip()}")
    return plan_path


def resubmit(args):
    directory = args.resume.expanduser().resolve()
    plan = json.loads((directory / "campaign.json").read_text())
    if plan["kind"] != args.kind:
        raise ValueError("Use the launcher matching this campaign's single/swarm kind")
    indices = []
    for task in plan["tasks"]:
        path = directory / "tasks" / f"task_{task['id']:03d}" / "task_status.json"
        state = json.loads(path.read_text()) if path.exists() else {}
        if args.retry_all or state.get("status") != "completed":
            indices.append(task["id"])
    if not indices:
        print("All tasks completed; nothing to submit")
        return
    if not args.dry_run:
        from run_task import validate_plan
        validate_plan(plan)
    command = json.loads((directory / "submission.json").read_text())["command"]
    command = [f"--array={','.join(map(str, indices))}%{args.max_parallel}" if part.startswith("--array=") else part
               for part in command]
    print(shlex.join(command))
    record = dict(command=command, submitted=False)
    if not args.dry_run:
        result = subprocess.run(command, check=True, capture_output=True, text=True)
        record.update(submitted=True, job_id=result.stdout.strip())
        print(f"Submitted: {result.stdout.strip()}")
    write_json(directory / "resubmissions" / (uuid.uuid4().hex + ".json"), record)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("single", "swarm"))
    default_root = Path(os.environ.get("ARES_CARC_GZ_ROOT", f"/scratch1/{os.environ.get('USER', 'awagh')}/ares-gazebo"))
    parser.add_argument("--output-root", type=Path, default=default_root / "campaigns")
    parser.add_argument("--image", type=Path, default=Path(os.environ.get("ARES_GZ_IMAGE", str(default_root / "runtime/jazzy-harmonic.sif"))))
    parser.add_argument("--matrix", type=Path)
    parser.add_argument("--video-root", type=Path,
                        default=Path("/scratch1/awagh/ares-training/results/sim_results"))
    parser.add_argument("--scenario", nargs="+")
    parser.add_argument("--start", nargs="+")
    parser.add_argument("--seeds", type=parse_seeds)
    parser.add_argument("--guidance", nargs="+", choices=GUIDANCE, default=["planner"])
    parser.add_argument("--comms", nargs="+", choices=("ideal", "nominal", "lossy"))
    parser.add_argument("--lidar-source", choices=("gazebo", "raycast"), default="gazebo")
    parser.add_argument("--model")
    parser.add_argument("--model-sha256")
    parser.add_argument("--account", default=os.environ.get("SLURM_ACCOUNT"))
    parser.add_argument("--partition", default="gpu")
    parser.add_argument("--gpus", type=int, default=1)
    parser.add_argument("--cpus", type=int)
    parser.add_argument("--memory")
    parser.add_argument("--time", default="08:00:00")
    parser.add_argument("--max-parallel", type=int, default=1)
    parser.add_argument("--software-rendering", action="store_true")
    parser.add_argument("--stop-time", type=float)
    parser.add_argument("--dry-run", action="store_true", help="save/print the complete plan without submitting or requiring weights/SIF")
    parser.add_argument("--resume", type=Path, help="resubmit incomplete array tasks from an existing frozen campaign")
    parser.add_argument("--retry-all", action="store_true", help="with --resume, revisit even completed tasks (valid cases are reused)")
    args = parser.parse_args()
    if args.max_parallel < 1 or args.gpus < 0 or (args.cpus is not None and args.cpus < 1):
        parser.error("Invalid resource count")
    if not args.software_rendering and args.gpus < 1:
        parser.error("NVIDIA rendering requires a GPU; select --software-rendering for CPU jobs")
    if args.stop_time is not None and (not math.isfinite(args.stop_time) or args.stop_time <= 0 or
                                       abs(args.stop_time * 10 - round(args.stop_time * 10)) > 1e-7):
        parser.error("--stop-time must be positive and a multiple of 0.1 s")
    if args.kind == "single" and (args.comms or args.lidar_source != "gazebo"):
        parser.error("--comms and --lidar-source overrides apply to swarm only")
    try:
        if args.resume:
            resubmit(args)
        else:
            prepare(args)
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        parser.exit(1, str(error) + "\n")


if __name__ == "__main__":
    main()
