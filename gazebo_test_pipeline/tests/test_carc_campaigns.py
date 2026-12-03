"""CARC matrix coverage, frozen snapshots, supervision and complete video output."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import pytest
import yaml

PIPELINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE / "carc"))
import campaign
import run_task
import videos


def matrix(kind):
    return yaml.safe_load((PIPELINE / "config" / ("single_drone_scenarios.yaml" if kind == "single"
                                                else "swarm_scenarios.yaml")).read_text())


@pytest.mark.parametrize("kind,tasks,missions", [("single", 12, 108), ("swarm", 13, 13)])
def test_complete_yaml_matrix_is_planner_only_without_dropping_calm_seeds(kind, tasks, missions):
    plan = campaign.task_matrix(kind, matrix(kind))
    assert len(plan) == tasks and all(t["guidance"] == "planner" for t in plan)
    count = sum(len(t["cases"]) * (len(t["cases"][0]["starts"]) if kind == "single" else 1) for t in plan)
    assert count == missions
    assert {t["scenario"] for t in plan} == {s["id"] for s in matrix(kind)["scenarios"]}
    if kind == "single":
        assert [c["seed"] for c in plan[0]["cases"]] == [1, 2, 3]


def test_comparison_overrides_do_not_merge_scenarios_or_radio_configs():
    tasks = campaign.task_matrix("swarm", matrix("swarm"), guidance=["planner", "governor"],
                                scenarios=["S1_intermittent"], seeds=[1, 2], comms=["ideal", "lossy"])
    assert len(tasks) == 2 and all(t["scenario"] == "S1_intermittent" and len(t["cases"]) == 4 for t in tasks)
    with pytest.raises(ValueError, match="Unknown starts"):
        campaign.task_matrix("single", matrix("single"), starts=["missing"])


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    (repo / "src/example.m").write_text("% frozen source\n")
    (repo / "scripts").mkdir()
    (repo / "scripts/initializeSingleUav.m").write_text("% fixture\n")
    (repo / "run_ares_gazebo.slurm").write_text("#!/bin/bash\n")
    config = repo / "gazebo_test_pipeline/config"
    config.mkdir(parents=True)
    (repo / "artifact").mkdir()
    model = repo / "artifact/model.mat"
    model.write_bytes(b"frozen native model fixture")
    for kind, filename in (("single", "single_drone_scenarios.yaml"), ("swarm", "swarm_scenarios.yaml")):
        data = matrix(kind)
        data["controller"].update(model_path="artifact/model.mat", model_sha256=campaign.sha256(model))
        (config / filename).write_text(yaml.safe_dump(data))
    image = tmp_path / "runtime.sif"
    image.write_bytes(b"image hash fixture")
    args = SimpleNamespace(kind="single", matrix=None, guidance=["planner"], scenario=None, seeds=None,
        start=None, comms=None, model=None, model_sha256=None, image=image, output_root=tmp_path / "output",
        dry_run=True, max_parallel=1, account="test-project", gpus=1, cpus=None, memory=None, time="08:00:00",
        partition="gpu", software_rendering=False, lidar_source="gazebo", stop_time=None,
        video_root=tmp_path / "sim_results", retry_all=False)
    monkeypatch.setattr(campaign, "REPO", repo)
    path = campaign.prepare(args)
    return args, path, json.loads(path.read_text()), repo


def test_prepared_sources_and_weights_survive_original_checkout_changes(prepared):
    _, _, plan, repo = prepared
    (repo / "src/example.m").write_text("changed later")
    (repo / "artifact/model.mat").write_bytes(b"later training artifact")
    run_task.validate_plan(plan)
    (Path(plan["snapshot"]) / "src/example.m").write_text("changed frozen copy")
    with pytest.raises(ValueError, match="Frozen source differs"):
        run_task.validate_plan(plan)


@pytest.mark.parametrize("name,message", [("model", "model checksum"), ("image", "image checksum")])
def test_worker_rejects_changed_frozen_inputs(prepared, name, message):
    _, _, plan, _ = prepared
    Path(plan[name]).write_bytes(b"corrupted")
    with pytest.raises(ValueError, match=message):
        run_task.validate_plan(plan)


def test_submission_makes_slurm_log_directory_before_sbatch_and_records_job(prepared, monkeypatch):
    args, _, _, _ = prepared
    args.dry_run = False
    original_run = campaign.subprocess.run
    def sbatch(command, **kwargs):
        if command[0] != "sbatch":
            return original_run(command, **kwargs)
        output = next(a.split("=", 1)[1] for a in command if a.startswith("--output="))
        assert Path(output).parent.is_dir()
        assert "--array=0-11%1" in command and "--gres=gpu:1" in command
        return SimpleNamespace(stdout="12345;discovery\n")
    monkeypatch.setattr(campaign.subprocess, "run", sbatch)
    path = campaign.prepare(args)
    assert json.loads((path.parent / "submission.json").read_text())["job_id"] == "12345;discovery"


def test_resume_resubmits_incomplete_tasks_with_original_resources(prepared):
    args, path, _, _ = prepared
    campaign.write_json(path.parent / "tasks/task_000/task_status.json", {"status": "completed"})
    args.resume = path.parent
    campaign.resubmit(args)
    record = json.loads(next((path.parent / "resubmissions").glob("*.json")).read_text())
    array = next(s for s in record["command"] if s.startswith("--array="))
    assert array == "--array=1,2,3,4,5,6,7,8,9,10,11%1"
    assert "--mem=32G" in record["command"] and not record["submitted"]


def test_case_commands_pin_model_and_keep_cbf_out(prepared):
    _, _, plan, _ = prepared
    task = plan["tasks"][0]
    command = run_task.case_arguments(plan, task, task["cases"][2], 50222)
    assert command[command.index("--seed") + 1] == "3" and "--seeds" not in command
    assert command[command.index("--model-sha256") + 1] == plan["model_sha256"]
    swarm = campaign.task_matrix("swarm", matrix("swarm"))[0]
    command = run_task.case_arguments(plan, swarm, swarm["cases"][0], 50222)
    assert command[command.index("--separation-filter") + 1] == "none"


@pytest.mark.parametrize("renderer", ["nvidia", "software"])
def test_container_home_and_ros_logs_use_writable_attempt_scratch(tmp_path, monkeypatch, renderer):
    monkeypatch.setenv("HOME", "/home1/awagh")
    monkeypatch.setenv("APPTAINERENV_HOME", "/legacy/unsupported")
    monkeypatch.setenv("SINGULARITYENV_HOME", "/legacy/unsupported")
    monkeypatch.setenv("APPTAINERENV_ROS_LOG_DIR", "/home1/awagh/.ros/log")
    plan = dict(directory=str(tmp_path), snapshot=str(PIPELINE.parent), image="fixture.sif", renderer=renderer)
    driver = run_task.Driver(plan, {"kind": "swarm"}, SimpleNamespace(domain=99), tmp_path)
    first = tmp_path / "calibration"
    env = driver.environment(first)
    command = driver.container(["python3", "scripts/diagnose.py"], first)
    assert command[command.index("--home") + 1] == f"{first / 'home'}:{first / 'home'}"
    assert "--no-home" not in command
    assert "APPTAINERENV_HOME" not in env and "SINGULARITYENV_HOME" not in env
    assert env["HOME"] == os.environ["HOME"] == "/home1/awagh"  # Host MATLAB keeps its home.
    assert env["APPTAINERENV_ROS_HOME"] == str(first / "home/.ros")
    assert env["APPTAINERENV_ROS_LOG_DIR"] == str(first / "home/.ros/log")
    for key in ("ROS_HOME", "ROS_LOG_DIR", "XDG_CACHE_HOME", "XDG_CONFIG_HOME", "XDG_STATE_HOME", "XDG_RUNTIME_DIR"):
        path = Path(env["APPTAINERENV_" + key])
        assert path.is_relative_to(first) and path.is_dir()
        probe = path / "write_probe"
        probe.write_text("writable")
        probe.unlink()
    if os.name != "nt":
        assert (first / "runtime").stat().st_mode & 0o777 == 0o700
    second = driver.environment(tmp_path / "render")
    assert second["APPTAINERENV_ROS_LOG_DIR"] != env["APPTAINERENV_ROS_LOG_DIR"]


@pytest.mark.skipif(os.name == "nt", reason="Actual ROS runtime check runs in Linux ROS container CI")
def test_actual_ros_logging_works_even_when_inherited_home_is_read_only(tmp_path):
    pytest.importorskip("rclpy")
    plan = dict(directory=str(tmp_path), snapshot=str(PIPELINE.parent), renderer="software")
    driver = run_task.Driver(plan, {"kind": "single"}, SimpleNamespace(domain=79), tmp_path)
    env = driver.environment(tmp_path / "attempt")
    env.update({k.removeprefix("APPTAINERENV_"): v for k, v in env.copy().items() if k.startswith("APPTAINERENV_")})
    # /sys is read-only even for root in the standard CI container. Exercise the
    # ROS_LOG_DIR override independently of the home-mount command construction.
    env["HOME"] = "/sys"
    command = ["bash", str(PIPELINE / "carc/container_entrypoint.sh"), sys.executable, "-c", '''
import rclpy
rclpy.init(domain_id=79)
node = rclpy.create_node('ares_scratch_logging_regression')
try:
    node.get_logger().info('ARES scratch logging verified')
finally:
    node.destroy_node()
    rclpy.shutdown()
''']
    broken = subprocess.run(command, env=dict(env, ROS_LOG_DIR="/sys/.ros/log"),
                            capture_output=True, text=True, timeout=30)
    assert broken.returncode != 0 and "Failed to create log directory" in broken.stderr
    result = subprocess.run(command, env=env, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
    logs = list(Path(env["ROS_LOG_DIR"]).rglob("*.log"))
    assert any("ARES scratch logging verified" in log.read_text() for log in logs)


def summary_fixture(root, passed=True, start="W1", run_id="unique-run"):
    run = root / run_id
    run.mkdir(parents=True)
    data = dict(schema="ares-gz-summary-v2", scenario="S0_baseline", seed=1, start_id=start,
                mission_success=passed, error=None, run_id=run_id)
    campaign.write_json(run / "summary.json", data)
    campaign.write_json(run / "manifest.json", {"controller_info": {"model_source_sha256": "pin", "guidance": "planner"}})
    return run


def test_a_caught_pipeline_error_cannot_be_treated_as_a_recorded_experiment(tmp_path):
    run = summary_fixture(tmp_path)
    task = dict(kind="single", scenario="S0_baseline", guidance="planner")
    case = dict(seed=1, starts=["W1"])
    assert len(run_task.recorded_results(tmp_path, task, case, "pin")) == 1
    data = json.loads((run / "summary.json").read_text())
    data["error"] = "Gazebo transport failed"
    campaign.write_json(run / "summary.json", data)
    with pytest.raises(RuntimeError, match="pipeline failed"):
        run_task.recorded_results(tmp_path, task, case, "pin")


def test_video_archives_use_exact_pass_fail_roots_and_preserve_configurations(tmp_path):
    root, destination = tmp_path / "recordings", tmp_path / "sim_results"
    entries = []
    for passed, run_id in [(True, "pass-run"), (False, "failed-run")]:
        run = summary_fixture(root, passed=passed, run_id=run_id)
        for view in videos.VIEWS:
            video = run / f"replay_{view}.mp4"
            video.write_bytes(b"encoding fixture; actual codecs are checked by container CI")
            entries.append(dict(path=str(video), summary=str(run / "summary.json"), view=view, sha256=campaign.sha256(video)))
    campaign.write_json(root / "video_results.json", entries)
    first = videos.archive(root, destination, "single_planner")
    second = videos.archive(root, destination, "single_governor")
    assert len(first) == len(second) == 4
    assert {Path(v["destination"]).parent for v in first} == {destination / "PASSED", destination / "FAILED"}
    assert len(list(destination.rglob("*.mp4"))) == 8
    assert videos.archive(root, destination, "single_planner") == first
    Path(entries[0]["path"]).write_bytes(b"corruption")
    with pytest.raises(ValueError, match="checksum mismatch"):
        videos.archive(root, destination, "single_planner")


def test_unrenderable_startup_failure_does_not_suppress_another_runs_videos(tmp_path, monkeypatch):
    valid = summary_fixture(tmp_path, run_id="recorded")
    (valid / "control.csv").write_text("time_s,n,e,d\n0,0,0,-7\n")
    missing = summary_fixture(tmp_path, passed=False, run_id="no-telemetry")
    for view in videos.VIEWS:
        (valid / f"replay_{view}.mp4").write_bytes(b"validated video fixture")
    monkeypatch.setattr(videos, "valid_mp4", lambda path: path.is_file())
    videos.render_all(tmp_path)
    report = json.loads((tmp_path / "video_results.json").read_text())
    assert len(report) == 2 and all(Path(r["summary"]).parent == valid for r in report)
    assert json.loads((tmp_path / "video_unavailable.json").read_text())[0]["summary"] == str(missing / "summary.json")


def test_task_finishes_failed_missions_but_requires_videos_and_recovers_without_reflying(prepared):
    _, _, plan, _ = prepared
    task = plan["tasks"][0]
    task["cases"] = task["cases"][:1]
    task["cases"][0]["starts"] = ["W1", "W2"]
    calls = []
    class FixtureDriver(run_task.Driver):
        def execute(self, command, attempt, *, matlab=False):
            attempt.mkdir(parents=True, exist_ok=True)
            if "scripts/diagnose.py" in command:
                calls.append("calibration")
                campaign.write_json(self.directory / "vehicle_calibration.json", {"all_checks_passed": True})
            elif "run_tests.py" in command:
                calls.append("flight")
                for start in task["cases"][0]["starts"]:
                    run = summary_fixture(attempt / "results", passed=start == "W1", start=start,
                                          run_id=start + "-unique")
                    (run / "control.csv").write_text("time_s,n,e,d\n0,0,0,-7\n")
                    campaign.write_json(run / "manifest.json", {"controller_info": {
                        "model_source_sha256": plan["model_sha256"], "guidance": "planner"}})
            else:
                calls.append("render")
                root = Path(command[-1])
                entries = []
                for summary in root.rglob("summary.json"):
                    for view in videos.VIEWS:
                        video = summary.parent / f"replay_{view}.mp4"
                        video.write_bytes(b"video fixture")
                        entries.append(dict(path=str(video), sha256=campaign.sha256(video), summary=str(summary), view=view))
                campaign.write_json(root / "video_results.json", entries)
    directory = Path(plan["directory"]) / "tasks/task_000"
    directory.mkdir(parents=True)
    driver = FixtureDriver(plan, task, SimpleNamespace(domain=99, port=50100), directory)
    assert driver.run() == 0 and calls == ["calibration", "flight", "render"]
    complete = json.loads((directory / "case_000/completion.json").read_text())
    assert complete["missions_passed"] == complete["missions_failed"] == 1
    assert len(complete["videos"]) == 4
    Path(complete["videos"][0]["destination"]).unlink()
    calls.clear()
    assert driver.run() == 0 and calls == ["calibration", "render"]
    calls.clear()
    assert driver.run() == 0 and calls == ["calibration"]


def executable(path, code):
    path.write_text("#!/usr/bin/env python3\n" + code)
    path.chmod(0o755)
    return str(path)


@pytest.mark.skipif(os.name == "nt", reason="CARC process/lease behavior is POSIX")
@pytest.mark.parametrize("interrupt", [False, True])
def test_host_matlab_supervision_uses_real_listener_readiness_and_saves_interruption(tmp_path, monkeypatch, interrupt):
    shim = executable(tmp_path / "apptainer", '''
import os, sys
args = sys.argv[1:]
os.chdir(args[args.index('--pwd') + 1])
command = args[args.index('/usr/local/bin/ares-gazebo-env') + 1:]
env = dict(os.environ)
env.update({k[len('APPTAINERENV_'):]:v for k,v in os.environ.items() if k.startswith('APPTAINERENV_')})
env['HOME'] = args[args.index('--home') + 1].split(':', 1)[1]
os.execvpe(command[0], command, env)
''')
    native = executable(tmp_path / "matlab", '''
import json, re, socket, struct, sys
port = int(re.search(r', (\\d+)\\)', sys.argv[-1]).group(1))
sock = socket.create_connection(('127.0.0.1', port))
def read(n):
    value=b''
    while len(value)<n:
        chunk=sock.recv(n-len(value))
        if not chunk: raise SystemExit(1)
        value+=chunk
    return value
while True:
    header=json.loads(read(struct.unpack('<I',read(4))[0]))
    read(struct.unpack('<I',read(4))[0])
    data=json.dumps({'ok':True}).encode()
    sock.sendall(struct.pack('<I',len(data))+data+struct.pack('<I',0))
    if header['type']=='quit': break
sock.close()
print('native closed', flush=True)
''')
    listener = Path(executable(tmp_path / "listener.py", '''
import os, sys, time
from pathlib import Path
from ares_gz.batch_signals import install_batch_signals
from ares_gz.matlab_bridge import MatlabBridge
install_batch_signals()
try:
    with MatlabBridge(port=int(sys.argv[1]), launch=False, connect_timeout_s=10) as bridge:
        bridge.request({'type':'ping'})
        if sys.argv[2]=='wait':
            Path(os.environ['TMPDIR'],'working').touch()
            time.sleep(20)
except InterruptedError:
    Path(os.environ['TMPDIR'],'partial.json').write_text('{}')
    raise
'''))
    real_which = run_task.shutil.which
    monkeypatch.setattr(run_task.shutil, "which", lambda name: shim if name == "apptainer" else real_which(name))
    monkeypatch.setenv("ARES_MATLAB", native)
    plan = dict(directory=str(tmp_path), snapshot=str(PIPELINE.parent), image="fixture.sif", renderer="nvidia")
    with run_task.Lease() as lease:
        driver = run_task.Driver(plan, {"kind": "single"}, lease, tmp_path)
        attempt = tmp_path / "attempt"
        thread = None
        if interrupt:
            def send_stop():
                deadline = time.monotonic() + 10
                while time.monotonic() < deadline and not (attempt / "tmp/working").exists():
                    time.sleep(.02)
                driver.interrupt(signal.SIGUSR1, None)
            thread = threading.Thread(target=send_stop, daemon=True)
            thread.start()
        try:
            if interrupt:
                with pytest.raises(RuntimeError, match="Container exit"):
                    driver.execute([sys.executable, str(listener), str(lease.port), "wait"], attempt, matlab=True)
                assert (attempt / "tmp/partial.json").exists()
            else:
                driver.execute([sys.executable, str(listener), str(lease.port), "finish"], attempt, matlab=True)
            assert "native closed" in (attempt / "matlab_1.log").read_text()
            assert not (attempt / "ready" / f"{lease.port}.ready").exists()
            invocation = json.loads((attempt / "invocation.json").read_text())
            assert invocation["runtime_revision"] == "scratch-home-v1"
            assert invocation["worker_sha256"] == campaign.sha256(run_task.__file__)
            assert invocation["container_home"] == str(attempt / "home")
            assert invocation["runtime_environment"]["ROS_LOG_DIR"] == str(attempt / "home/.ros/log")
            assert set(invocation["runtime_environment"]) == {
                "ROS_HOME", "ROS_LOG_DIR", "XDG_CACHE_HOME", "XDG_CONFIG_HOME",
                "XDG_STATE_HOME", "XDG_RUNTIME_DIR", "TMPDIR"}
            assert "CARC runtime=scratch-home-v1" in (attempt / "console.log").read_text()
        finally:
            if thread:
                thread.join(timeout=2)


def test_ci_retains_matlab_job_and_checks_actual_runtime_and_videos():
    path = PIPELINE.parent / ".github/workflows/matlab-ci.yml"
    data = yaml.load(path.read_text(), Loader=yaml.BaseLoader)
    assert "single-uav-mission" in data["jobs"]
    steps = data["jobs"]["gazebo-pipeline"]["steps"]
    scripts = "\n".join(s.get("run", "") for s in steps)
    assert "ci_smoke.py" in scripts and "docker build" in scripts and "--dry-run" in scripts


def test_native_linux_model_paths_do_not_require_wsl(monkeypatch):
    from ares_gz import matlab_bridge
    monkeypatch.setenv("ARES_MATLAB_PLATFORM", "linux")
    monkeypatch.setattr(matlab_bridge.subprocess, "run", lambda *a, **k: pytest.fail("WSL conversion on CARC"))
    assert matlab_bridge.windows_path("/scratch1/awagh/model.mat") == "/scratch1/awagh/model.mat"
    monkeypatch.setenv("ARES_MATLAB_PLATFORM", "auto")
    monkeypatch.setattr(matlab_bridge.shutil, "which", lambda _: None)
    assert matlab_bridge.windows_path("/scratch1/awagh/model.mat") == "/scratch1/awagh/model.mat"


@pytest.mark.skipif(os.name == "nt", reason="Bash/Slurm signal semantics are POSIX")
def test_slurm_shell_forwards_warning_and_returns_driver_status(tmp_path):
    root = tmp_path / "repo"
    scripts = root / "gazebo_test_pipeline/carc"
    scripts.mkdir(parents=True)
    marker = tmp_path / "started"
    stopped = tmp_path / "stopped"
    (scripts / "run_task.py").write_text(f'''
import signal, sys, time
from pathlib import Path
def stop(signum, frame):
    Path({str(stopped)!r}).touch()
    raise SystemExit(130)
signal.signal(signal.SIGUSR1, stop)
Path({str(marker)!r}).touch()
time.sleep(20)
''')
    script = PIPELINE.parent / "run_ares_gazebo.slurm"
    process = subprocess.Popen(["bash", str(script), "fixture.json", str(root), sys.executable])
    try:
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and not marker.exists():
            time.sleep(.02)
        assert marker.exists()
        process.send_signal(signal.SIGUSR1)
        assert process.wait(timeout=5) == 130 and stopped.exists()
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=3)
