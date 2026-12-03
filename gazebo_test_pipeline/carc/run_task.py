#!/usr/bin/env python3
"""Execute one frozen CARC array task: host MATLAB + container ROS/Gazebo.

Exit 0 means all experiments and their videos were recorded, even when their
mission scores are FAIL. Infrastructure/video errors exit 1; interruptions 130.
"""
from __future__ import annotations
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import uuid

from campaign import sha256, write_json
from videos import archive, has_telemetry

RUNTIME_REVISION = "scratch-home-v1"


class Lease:
    """A node-local, cross-job/user ROS-domain and TCP-port lease."""
    def __enter__(self):
        import fcntl
        directory = Path(tempfile.gettempdir()) / "ares-gazebo-domains"
        try:
            directory.mkdir(mode=0o1777)
            directory.chmod(0o1777)
        except FileExistsError:
            pass
        # Keep DDS ports below Linux's usual ephemeral UDP port range.
        for offset in range(21):
            domain = 80 + (os.getpid() + offset) % 21
            path = directory / f"domain-{domain}.lock"
            try:
                fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o666)
                os.fchmod(fd, 0o666)
            except FileExistsError:
                fd = os.open(path, os.O_RDWR | os.O_NOFOLLOW)
            handle = os.fdopen(fd, "w")
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                handle.close()
                continue
            port = 46000 + domain * 4
            try:
                with ExitStack() as stack:
                    for value in range(port, port + 3):
                        sock = stack.enter_context(socket.socket())
                        sock.bind(("0.0.0.0", value))
            except OSError:
                handle.close()
                continue
            self.handle, self.domain, self.port = handle, domain, port
            return self
        raise RuntimeError("No free node-local ROS domain/port lease")

    def __exit__(self, *exc):
        self.handle.close()


def validate_plan(plan):
    if plan.get("schema") != "ares-gz-carc-v1":
        raise ValueError("Unsupported campaign manifest")
    root = Path(plan["snapshot"])
    for name, expected in plan["source_sha256"].items():
        if not (root / name).resolve().is_relative_to(root.resolve()) or sha256(root / name) != expected:
            raise ValueError(f"Frozen source differs: {name}")
    if sha256(plan["model"]) != plan["model_sha256"]:
        raise ValueError("Frozen model checksum mismatch")
    if not plan.get("image_sha256") or sha256(plan["image"]) != plan["image_sha256"]:
        raise ValueError("Container image checksum mismatch; prepare a non-preview campaign with the real SIF")


def case_arguments(plan, task, case, port):
    kind = task["kind"]
    command = ["python3", "run_tests.py" if kind == "single" else "run_swarm_tests.py",
               "--matrix", plan["matrix"], "--scenario", task["scenario"],
               "--controller", "map-temporal-cnn", "--guidance", task["guidance"],
               "--model", plan["model"], "--model-sha256", plan["model_sha256"],
               "--manual-matlab", "--port", str(port), "--campaign", "run"]
    if kind == "single":
        # Explicit --seed avoids the local CLI's two-seed deduplication in calm cases.
        command += ["--seed", str(case["seed"]), "--workers", "1", "--start", *case["starts"]]
    else:
        command += ["--seeds", str(case["seed"]), "--comms", case["comms"],
                    "--separation-filter", "none", "--lidar-source", plan["lidar_source"]]
    if plan.get("stop_time") is not None:
        command += ["--stop-time", str(plan["stop_time"])]
    if plan["renderer"] == "software":
        command.append("--no-headless-rendering")
    return command


def recorded_results(root, task, case, model_sha):
    """Do not accept a CLI exit code alone: it can have caught a pipeline failure."""
    summaries = []
    for path in Path(root).rglob("summary.json"):
        s = json.loads(path.read_text())
        if s.get("scenario") != task["scenario"] or s.get("seed") != case["seed"]:
            continue
        if s.get("error") is not None:
            raise RuntimeError(f"Experiment pipeline failed: {s['error']}")
        m = json.loads((path.parent / "manifest.json").read_text())
        infos = [m["controller_info"]] if task["kind"] == "single" else list(m["controller_info"].values())
        if not infos or any(i.get("model_source_sha256") != model_sha or i.get("guidance") != task["guidance"] for i in infos):
            raise RuntimeError("Recorded controller/model differs from requested frozen configuration")
        if task["kind"] == "swarm" and (s.get("separation_filter") != "none" or s.get("comms") != case["comms"]):
            raise RuntimeError("Unexpected separation filter or radio profile in the recorded experiment")
        summaries.append((path, s))
    expected = set(case["starts"]) if task["kind"] == "single" else {"swarm"}
    observed = [s.get("start_id", "swarm") for _, s in summaries]
    if set(observed) != expected or len(observed) != len(expected):
        raise RuntimeError(f"Incomplete/duplicate results: expected {expected}, got {observed}")
    return summaries


def stop_process(process):
    if process.poll() is None:
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                return
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait(timeout=3)


def descendant_of(pid, ancestor):
    """Apptainer can change process groups; validate ancestry, not a shared SID."""
    for _ in range(64):
        if pid == ancestor:
            return True
        if pid <= 1:
            return False
        fields = Path(f"/proc/{pid}/status").read_text().splitlines()
        pid = int(next(line.split()[1] for line in fields if line.startswith("PPid:")))
    return False


class Driver:
    def __init__(self, plan, task, lease, directory):
        self.plan, self.task, self.lease, self.directory = plan, task, lease, directory
        self.stopping = False
        self.child = None
        self.pid_file = None

    def interrupt(self, signum, frame):
        self.stopping = True
        if self.child is not None and self.child.poll() is None:
            try:
                pid = json.loads(self.pid_file.read_text())["pid"]
                if not descendant_of(pid, self.child.pid):
                    raise ValueError("Unrelated runner PID")
                os.kill(pid, signal.SIGUSR1)
            except (OSError, ValueError, KeyError, TypeError):
                self.child.send_signal(signal.SIGTERM)

    def container(self, command, attempt):
        p = self.plan
        # HOME is managed by Apptainer, not APPTAINERENV_HOME (which it rejects).
        # Use the same scratch path inside/outside, including for ROS and caches.
        home = attempt / "home"
        args = [shutil.which("apptainer") or "apptainer", "exec", "--cleanenv",
                "--home", f"{home}:{home}",
                "--bind", f"{p['directory']}:{p['directory']}",
                "--bind", f"{p['snapshot']}:{p['snapshot']}:ro",
                "--pwd", str(Path(p["snapshot"]) / "gazebo_test_pipeline")]
        if p["renderer"] == "nvidia":
            args.append("--nv")
            vendor = Path("/usr/share/glvnd/egl_vendor.d")
            if vendor.is_dir():
                args += ["--bind", f"{vendor}:{vendor}:ro"]
        args += [p["image"], "/usr/local/bin/ares-gazebo-env"]
        if p["renderer"] == "software":
            args += ["xvfb-run", "-a"]
        return args + command

    def environment(self, attempt):
        plan, lease = self.plan, self.lease
        self.pid_file = attempt / "runner_pid.json"
        home = attempt / "home"
        values = dict(ARES_MATLAB_PLATFORM="linux", ARES_ROS_DOMAIN=str(lease.domain),
                      ARES_GZ_RESULTS_ROOT=str(attempt / "results"),
                      ARES_GZ_CALIBRATION_FILE=str(self.directory / "vehicle_calibration.json"),
                      ARES_GZ_BATCH="1", ARES_GZ_PID_FILE=str(self.pid_file),
                      ARES_MATLAB_READY_DIR=str(attempt / "ready"),
                      CYCLONEDDS_URI="file://" + plan["snapshot"] + "/gazebo_test_pipeline/config/cyclonedds_local.xml",
                      RMW_IMPLEMENTATION="rmw_cyclonedds_cpp", PYTHONUNBUFFERED="1",
                      PYTHONPATH=plan["snapshot"] + "/gazebo_test_pipeline",
                      ROS_HOME=str(home / ".ros"), ROS_LOG_DIR=str(home / ".ros/log"),
                      XDG_CACHE_HOME=str(home / ".cache"), XDG_CONFIG_HOME=str(home / ".config"),
                      XDG_STATE_HOME=str(home / ".local/state"), XDG_RUNTIME_DIR=str(attempt / "runtime"),
                      TMPDIR=str(attempt / "tmp"), OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        if plan["renderer"] == "software":
            values.update(LIBGL_ALWAYS_SOFTWARE="1", ARES_GZ_HEADLESS_RENDERING="0")
        for name in ("home", "tmp", "ready", "results"):
            (attempt / name).mkdir(parents=True, exist_ok=True)
        for name in ("ROS_HOME", "ROS_LOG_DIR", "XDG_CACHE_HOME", "XDG_CONFIG_HOME", "XDG_STATE_HOME", "XDG_RUNTIME_DIR"):
            Path(values[name]).mkdir(parents=True, exist_ok=True)
        Path(values["XDG_RUNTIME_DIR"]).chmod(0o700)
        env = dict(os.environ)
        # Also discard legacy exports from the submitting shell.
        env.pop("APPTAINERENV_HOME", None)
        env.pop("SINGULARITYENV_HOME", None)
        env.update({"APPTAINERENV_" + key: value for key, value in values.items()})
        return env

    def execute(self, command, attempt, *, matlab=False):
        attempt.mkdir(parents=True, exist_ok=True)
        env = self.environment(attempt)
        processes = []
        with ExitStack() as stack:
            log = stack.enter_context((attempt / "console.log").open("w"))
            invocation = self.container(command, attempt)
            # Record only our directory settings, never the complete host environment.
            runtime_env = {key: env["APPTAINERENV_" + key] for key in (
                "ROS_HOME", "ROS_LOG_DIR", "XDG_CACHE_HOME", "XDG_CONFIG_HOME",
                "XDG_STATE_HOME", "XDG_RUNTIME_DIR", "TMPDIR")}
            worker = Path(__file__).resolve()
            worker_sha = sha256(worker)
            header = (f"CARC runtime={RUNTIME_REVISION} worker={worker} sha256={worker_sha}\n"
                      f"Container HOME={attempt / 'home'} ROS_LOG_DIR={runtime_env['ROS_LOG_DIR']}\n")
            print(header, end="", flush=True)
            log.write(header)
            log.flush()
            write_json(attempt / "invocation.json", dict(command=invocation, ros_domain=self.lease.domain,
                       runtime_revision=RUNTIME_REVISION, worker=str(worker), worker_sha256=worker_sha,
                       container_home=str(attempt / "home"), runtime_environment=runtime_env,
                       matlab_ports=list(range(self.lease.port, self.lease.port + (3 if self.task["kind"] == "swarm" else 1)))))
            self.child = subprocess.Popen(invocation, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                if matlab:
                    ports = list(range(self.lease.port, self.lease.port + (3 if self.task["kind"] == "swarm" else 1)))
                    deadline = time.monotonic() + 180
                    while not all((attempt / "ready" / f"{port}.ready").exists() for port in ports):
                        if self.stopping or self.child.poll() is not None or time.monotonic() > deadline:
                            raise RuntimeError(f"MATLAB listeners did not become ready; see {attempt / 'console.log'}")
                        time.sleep(0.1)
                    if self.stopping:
                        raise InterruptedError("Batch stop requested")
                    executable = os.environ.get("ARES_MATLAB") or shutil.which("matlab")
                    if not executable:
                        raise RuntimeError("Native Linux MATLAB not found; load a CARC MATLAB module or set ARES_MATLAB")
                    for number, port in enumerate(ports):
                        output = stack.enter_context((attempt / f"matlab_{number + 1}.log").open("w"))
                        native_env = dict(os.environ, TMPDIR=str(attempt / "tmp"),
                                          ARES_MATLAB_VALIDATION_DIR=str(attempt / f"matlab_validation_{number + 1}"))
                        processes.append(subprocess.Popen([executable, "-batch", f"runGuidanceBridge('127.0.0.1', {port})"],
                            cwd=Path(self.plan["snapshot"]) / "gazebo_test_pipeline/matlab", env=native_env,
                            stdout=output, stderr=subprocess.STDOUT, start_new_session=True))
                stop_deadline = None
                while self.child.poll() is None:
                    if self.stopping:
                        stop_deadline = stop_deadline or time.monotonic() + 60
                        if time.monotonic() > stop_deadline:
                            break
                    elif any(p.poll() not in (None, 0) for p in processes):
                        raise RuntimeError(f"MATLAB exited with an error; inspect logs in {attempt}")
                    time.sleep(0.2)
                code = self.child.poll()
                if code != 0 or self.stopping:
                    raise RuntimeError(f"Container exit {code}; inspect {attempt / 'console.log'}")
            finally:
                stop_process(self.child)
                for process in processes:
                    stop_process(process)
                self.child = None

    def render_attempt(self, attempt, case):
        root = attempt / "results"
        summaries = [p for p in root.rglob("summary.json") if "mission_success" in json.loads(p.read_text())]
        if not summaries:
            return []
        if not any(has_telemetry(path) for path in summaries):
            write_json(attempt / "video_unavailable.json", dict(reason="No recorded flight telemetry"))
            return []
        render = attempt / ("render_" + uuid.uuid4().hex[:8])
        try:
            self.execute(["python3", "carc/videos.py", str(root)], render)
        finally:
            configuration = f"{self.task['kind']}_{self.task['guidance']}_{case['comms'] or 'no-radio'}"
            outputs = archive(root, self.plan["video_root"], configuration)
        return outputs

    @staticmethod
    def completion(case, summaries, videos):
        return dict(case=case, summaries=[dict(path=str(p), sha256=sha256(p)) for p, _ in summaries], videos=videos,
                    missions_passed=sum(s["mission_success"] for _, s in summaries),
                    missions_failed=sum(not s["mission_success"] for _, s in summaries))

    def run(self):
        state = dict(status="running", task=self.task, slurm_job_id=os.environ.get("SLURM_JOB_ID"),
                     node=socket.gethostname(), ros_domain=self.lease.domain, cases=[])
        status = self.directory / "task_status.json"
        write_json(status, state)
        try:
            # Recalibrate in every allocation, never overwrite the tracked Windows calibration.
            calibration = self.directory / ("calibration_" + uuid.uuid4().hex[:8])
            command = ["python3", "scripts/diagnose.py"]
            if self.plan["renderer"] == "software":
                command.append("--no-headless-rendering")
            self.execute(command, calibration)
            shutil.copy2(self.directory / "vehicle_calibration.json", calibration / "vehicle_calibration.json")
            for index, case in enumerate(self.task["cases"]):
                if self.stopping:
                    raise InterruptedError("Batch stop requested")
                directory = self.directory / f"case_{index:03d}"
                completion = directory / "completion.json"
                if completion.exists():
                    saved = json.loads(completion.read_text())
                    if saved.get("case") == case and all(Path(v["destination"]).is_file() and
                        sha256(v["destination"]) == v["sha256"] for v in saved.get("videos", [])) and saved.get("videos") and all(
                        Path(s["path"]).is_file() and sha256(s["path"]) == s["sha256"] for s in saved.get("summaries", [])) and saved.get("summaries"):
                        state["cases"].append(saved)
                        continue
                # Recover interrupted rendering and export partial failed-flight
                # footage before attempting another flight. Valid telemetry is reused.
                recovered = None
                for previous in sorted(directory.glob("attempt_*")):
                    previous_videos = self.render_attempt(previous, case)
                    try:
                        previous_summaries = recorded_results(previous / "results", self.task, case, self.plan["model_sha256"])
                    except (RuntimeError, KeyError, ValueError):
                        continue
                    if len(previous_videos) == 2 * len(previous_summaries):
                        recovered = self.completion(case, previous_summaries, previous_videos)
                if recovered is not None:
                    write_json(completion, recovered)
                    state["cases"].append(recovered)
                    write_json(status, state)
                    continue
                attempt = directory / ("attempt_" + os.environ.get("SLURM_JOB_ID", "local") + "_" + uuid.uuid4().hex[:8])
                experiment_error = None
                summaries = []
                try:
                    self.execute(case_arguments(self.plan, self.task, case, self.lease.port), attempt, matlab=True)
                    summaries = recorded_results(attempt / "results", self.task, case, self.plan["model_sha256"])
                except Exception as error:
                    experiment_error = error
                if self.stopping:
                    raise InterruptedError("Batch interrupted; saved telemetry remains in this attempt")
                # Render separately: the interactive CLI intentionally catches video failures;
                # a CARC task must fail/retry until every requested MP4 has been exported.
                videos = self.render_attempt(attempt, case)
                if experiment_error is not None:
                    raise experiment_error
                if len(videos) != 2 * len(summaries):
                    raise RuntimeError("Incomplete video archive; case will be retried")
                saved = self.completion(case, summaries, videos)
                write_json(completion, saved)
                state["cases"].append(saved)
                write_json(status, state)
            state["status"] = "completed"
            return 0
        except Exception as error:
            state.update(status="interrupted" if self.stopping else "failed", error=str(error))
            print(f"Task {self.task['id']}: {state['status']}: {error}", file=sys.stderr, flush=True)
            return 130 if self.stopping else 1
        finally:
            write_json(status, state)


def main():
    import fcntl
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--task-id", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", "0")))
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    directory = Path(plan["directory"]) / "tasks" / f"task_{args.task_id:03d}"
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "worker.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("This campaign task already has an active worker", file=sys.stderr)
            return 1
        try:
            validate_plan(plan)
            if not 0 <= args.task_id < len(plan["tasks"]):
                raise ValueError("Array task index outside campaign")
            with Lease() as lease:
                driver = Driver(plan, plan["tasks"][args.task_id], lease, directory)
                for signum in (signal.SIGUSR1, signal.SIGTERM, signal.SIGINT):
                    signal.signal(signum, driver.interrupt)
                return driver.run()
        except Exception as error:
            write_json(directory / "task_status.json", dict(status="failed", error=str(error)))
            print(str(error), file=sys.stderr)
            return 1


if __name__ == "__main__":
    raise SystemExit(main())
