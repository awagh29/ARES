"""Goal telemetry at control rate, including holds, delayed requests and failures."""

import csv
import json
from types import SimpleNamespace

import numpy as np
import pytest

from ares_gz.swarm.agent import DroneAgent
from ares_gz.swarm.goal_logging import GOAL_LOG_FIELDS, GOAL_STATE_FIELDS, export_recorded_goals, goal_record


def test_loaded_goal_is_distinct_from_latest_request_and_attempt():
    agent = DroneAgent("UAV1")
    initial = [30.0, 35.0, -7.0, 0.0, 0.0, 0.0]
    waiting = goal_record(agent, initial, 0.0, True)
    assert [waiting[key] for key in GOAL_STATE_FIELDS] == initial
    assert waiting["goal_source"] == "initial" and waiting["agent_holding"] == 1
    assert agent.goal_ned is None  # logging must not enable flight before the first task

    agent.goal_ned = np.array([10.0, 12.0, -7.0])
    agent.downlink = SimpleNamespace(time_s=0.1, seq=4, mode="NOMINAL", task_id="E2", task_kind="explore",
                                     target_ned=np.array([20.0, 21.0, -7.0]), speed_cap=1.5)
    record = goal_record(agent, initial, 0.1, True, agent.goal_ned, "accepted")
    assert set(record) == set(GOAL_LOG_FIELDS)
    assert record["goal_n"] == record["retarget_goal_n"] == 10.0
    assert record["requested_goal_n"] == 20.0 and record["task"] == "E2"
    assert record["agent_holding"] == 1  # the new request has not been loaded yet

    stale = goal_record(agent, initial, 1.0, True)
    assert stale["agent_mode"] == "COMMS-LOSS" and stale["agent_holding"] == 1
    assert stale["goal_n"] == 10.0 and stale["retarget_status"] == ""


def test_legacy_export_preserves_every_tick_and_labels_reconstructed_components(tmp_path):
    initial = [30, 35, -7, 0, 0, 0]
    (tmp_path / "manifest.json").write_text(json.dumps({
        "hub": {"altitude_down": -7}, "options": {d: {"GoalState": initial} for d in ("UAV1", "UAV2")}}))
    for drone in ("UAV1", "UAV2"):
        folder = tmp_path / "drones" / drone
        folder.mkdir(parents=True)
        with (folder / "control.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["time_s", "goal_n", "goal_e", "planner_target_n"])
            writer.writeheader()
            writer.writerows([
                {"time_s": 0, "goal_n": "", "goal_e": "", "planner_target_n": 99},
                {"time_s": 0.01, "goal_n": 4, "goal_e": 8, "planner_target_n": 99},
                {"time_s": 0.02, "goal_n": 4, "goal_e": 8, "planner_target_n": 99},
            ])
    path, count = export_recorded_goals(tmp_path)
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert count == 6
    assert [(float(r["time_s"]), r["drone"]) for r in rows] == [
        (t, d) for t in (0.0, 0.01, 0.02) for d in ("UAV1", "UAV2")]
    assert [float(rows[0][key]) for key in GOAL_STATE_FIELDS] == initial
    assert rows[0]["goal_source"] == "manifest-initial"
    assert [float(rows[2][key]) for key in GOAL_STATE_FIELDS] == [4, 8, -7, 0, 0, 0]
    assert rows[2]["goal_source"] == "control-ne+manifest-altitude+zero-velocity"
    assert rows[2]["goal_changed"] == "1" and rows[4]["goal_changed"] == "0"


def test_export_uses_recorded_full_state_without_replacing_altitude(tmp_path):
    (tmp_path / "manifest.json").write_text("{}")
    folder = tmp_path / "drones" / "UAV1"
    folder.mkdir(parents=True)
    state = [1, 2, -9, 0, 0, 0]
    with (folder / "control.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["time_s", *GOAL_STATE_FIELDS])
        writer.writeheader()
        writer.writerow({"time_s": 0, **dict(zip(GOAL_STATE_FIELDS, state))})
    path, count = export_recorded_goals(tmp_path)
    with path.open(newline="") as stream:
        record = next(csv.DictReader(stream))
    assert count == 1 and record["goal_source"] == "control"
    assert [float(record[key]) for key in GOAL_STATE_FIELDS] == state


@pytest.mark.parametrize("fail_at", [None, 0.12])
def test_runner_streams_all_drone_goals_each_tick_and_keeps_them_on_failure(tmp_path, monkeypatch, fail_at):
    from ares_gz.controllers.map_temporal import MapTemporalController
    from ares_gz.frames import ned_to_enu
    from ares_gz.gazebo import OdometrySample
    from ares_gz.matlab_bridge import BridgeError
    from ares_gz.swarm import run_swarm as runner
    from ares_gz.wind import WindProfile

    specs = [runner.DroneSpec("UAV1", 0, 15, (30, 35)), runner.DroneSpec("UAV2", 4, 19, (30, 29)),
             runner.DroneSpec("UAV3", 0, 23, (24, 35))]
    closed = []

    class Session:
        missed_scans = step_retries = 0

        def __init__(self, *args, **kwargs):
            self.odometry_by = {spec.model: [OdometrySample(0, ned_to_enu([spec.north, spec.east, -7]),
                                (1, 0, 0, 0), np.zeros(3), np.zeros(3))] for spec in specs}

        def start(self):
            pass

        def close(self):
            closed.append(True)

        def step(self, time_s, **kwargs):
            if fail_at is not None and time_s >= fail_at:
                raise RuntimeError("test simulator failure")

        def enable_controller(self, *args):
            pass

        send_velocity = set_force_enu = enable_controller

    class Bridge:
        def __init__(self, reject):
            self.reject = reject

        def init(self, options, *args):
            self.position = options["StartState"][:3]
            return {}

        def retarget(self, *args):
            if self.reject:
                raise BridgeError("test rejected target")

        def step(self, *args, **kwargs):
            return {"desired_position": self.position}

        def end_run(self):
            pass

    monkeypatch.setattr(runner, "GazeboSession", Session)
    monkeypatch.setattr(runner.CommandMapper, "load", lambda: runner.CommandMapper())
    monkeypatch.setattr(runner.Hub, "target_for", lambda self, record:
                        (np.array([10.0, 20.0, -7.0]), 1.5, "E-test", "explore"))
    config = runner.SwarmConfig("goal-logging-test", "healthy", WindProfile(), 513, specs, [],
                                mission={"StopTimeS": 0.3}, lidar_source="raycast")
    controllers = {s.id: MapTemporalController(Bridge(s.id == "UAV2"), "test.mat") for s in specs}
    summary = runner.run_swarm(config, controllers, output_root=tmp_path, verbose=False)
    folder = next((tmp_path / config.scenario).iterdir())
    with (folder / "logs" / "goal_states.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    ticks = 31 if fail_at is None else 12
    assert len(rows) == ticks * len(specs)
    assert [(float(r["time_s"]), r["drone"]) for r in rows] == [
        (round(k * 0.01, 9), s.id) for k in range(ticks) for s in specs]
    assert closed == [True]
    assert summary["end_reason"] == ("time-limit" if fail_at is None else "pipeline-error")
    for spec in specs:
        own = [r for r in rows if r["drone"] == spec.id]
        assert [float(own[0][key]) for key in GOAL_STATE_FIELDS] == [*spec.slot, -7, 0, 0, 0]
        attempts = [r for r in own if r["retarget_status"]]
        assert len(attempts) == 1 and float(attempts[0]["time_s"]) == 0.1
        if spec.id == "UAV2":
            assert attempts[0]["retarget_status"] == "rejected"
            assert "test rejected target" in attempts[0]["retarget_error"]
            assert attempts[0]["goal_n"] == "30.0" and attempts[0]["agent_holding"] == "1"
        else:
            assert attempts[0]["retarget_status"] == "accepted"
            assert attempts[0]["goal_n"] == "10.0" and attempts[0]["goal_source"] == "retarget"
        with (folder / "drones" / spec.id / "control.csv").open(newline="") as stream:
            control = list(csv.DictReader(stream))
        assert [{key: r[key] for key in GOAL_LOG_FIELDS} for r in control] == own
