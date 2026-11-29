"""Local setup, frozen-artifact selection and explicit controller policy checks."""
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from ares_gz import matlab_bridge, model_artifact
from ares_gz.controllers import CONTROLLER_SPECS, describe_controllers, make_controller
from ares_gz.controllers.map_temporal import MapTemporalController
from ares_gz.matlab_bridge import BridgeError
from ares_gz.navigation.options import NavigationOptions
from ares_gz.scenarios import load_matrix
from ares_gz.swarm.agent import DroneAgent


def test_frozen_model_pin_rejects_changed_file(tmp_path, monkeypatch):
    model = tmp_path / "model.mat"
    model.write_bytes(b"frozen weights")
    monkeypatch.setattr(model_artifact, "windows_path", str)
    expected = hashlib.sha256(model.read_bytes()).hexdigest()
    path, info = model_artifact.resolve_model(str(model), expected)
    assert Path(path) == model and info["resolved_sha256"] == expected
    model.write_bytes(b"different weights")
    with pytest.raises(ValueError, match="checksum mismatch"):
        model_artifact.resolve_model(str(model), expected)


def test_corrupted_cached_export_is_not_silently_reused(tmp_path, monkeypatch):
    checkpoint = tmp_path / "best.pt"
    checkpoint.write_bytes(b"checkpoint")
    export = tmp_path / "exports" / "a"
    export.mkdir(parents=True)
    (export / "model.mat").write_bytes(b"corrupt")
    (export / "export_manifest.json").write_text(json.dumps({
        "checkpoint_sha256": model_artifact.sha256(checkpoint), "model_mat_sha256": "0" * 64}))
    monkeypatch.setattr(model_artifact, "EXPORT_ROOT", export.parent)
    with pytest.raises(ValueError, match="Cached native model checksum mismatch"):
        model_artifact.resolve_model(str(checkpoint))


def test_matlab_explicit_install_and_invalid_override(tmp_path, monkeypatch):
    executable = tmp_path / "matlab.exe"
    executable.touch()
    monkeypatch.setenv("ARES_MATLAB", str(executable))
    assert matlab_bridge.find_matlab() == str(executable)
    with pytest.raises(BridgeError, match="MATLAB not found"):
        matlab_bridge.find_matlab(str(tmp_path / "missing.exe"))


def test_controller_registry_exposes_capabilities_and_rejects_unknown():
    assert CONTROLLER_SPECS["map-temporal-cnn"].swarm
    assert not CONTROLLER_SPECS["map-correction"].swarm
    assert "planner|governor|vfh" in describe_controllers()
    with pytest.raises(ValueError, match="Unknown controller"):
        make_controller("not-a-controller")


def test_exact_scenario_id_does_not_also_select_prefixed_variant():
    from run_swarm_tests import load, select, DEFAULT_MATRIX
    data = load(DEFAULT_MATRIX)
    assert [s["id"] for s in select(data, ["S1_intermittent"])] == ["S1_intermittent"]
    assert len(select(data, ["S1"])) == 2
    assert [s.id for s in load_matrix().select(["S1_intermittent"])] == ["S1_intermittent"]


def test_matlab_reply_must_match_selected_weights():
    bridge = SimpleNamespace(init=lambda *args: {"source_sha256": "wrong"})
    controller = MapTemporalController(bridge, "model.mat", expected_model_sha256="expected")
    with pytest.raises(BridgeError, match="different model checksum"):
        controller.start(NavigationOptions())


@pytest.mark.parametrize("overrides", [{"all_checks_passed": False}, {"gain_per_s": float("nan")},
                                      {"frame": "unknown"}])
def test_failed_or_invalid_calibration_is_rejected(tmp_path, monkeypatch, overrides):
    from ares_gz import run
    calibration = tmp_path / "calibration.json"
    calibration.write_text(json.dumps(dict({"all_checks_passed": True, "gain_per_s": 1.4,
                                            "frame": "heading"}, **overrides)))
    monkeypatch.setattr(run, "CALIBRATION_FILE", calibration)
    with pytest.raises(ValueError, match="calibration failed"):
        run.CommandMapper.load()


def test_no_cbf_policy_never_calls_the_filter(monkeypatch):
    from ares_gz.swarm import agent as module
    def forbidden(*args, **kwargs):
        pytest.fail("CBF invoked with separation_filter=none")
    monkeypatch.setattr(module, "filter_velocity", forbidden)
    agent = DroneAgent("UAV1", separation_filter="none")
    agent.goal_ned = np.array([10, 0, -7])
    agent.downlink = SimpleNamespace(time_s=0, mode="TRUSTED", target_ned=agent.goal_ned,
        speed_cap=1.0, gamma=1.0, contracts=[], stamps=[], neighbour_speed=[])
    assert np.allclose(agent.filter(0, [0, 0, -7], [2, 0, 0]), [1, 0, 0])
    assert agent.last_filter["filter_enabled"] == 0


def test_cbf_requires_explicit_opt_in(monkeypatch):
    from ares_gz.swarm import agent as module
    called = []
    def filter_velocity(nominal, *args):
        called.append(True)
        return nominal * 0, {}
    monkeypatch.setattr(module, "filter_velocity", filter_velocity)
    agent = DroneAgent("UAV1", separation_filter="cbf")
    agent.filter(0, [0, 0, -7], [1, 0, 0])
    assert called and agent.last_filter["filter_enabled"] == 1


def test_partial_swarm_startup_closes_successful_matlab_peers(tmp_path, monkeypatch):
    from ares_gz.swarm.run_swarm import build_controllers
    closed = []
    def bridge(**kwargs):
        port = kwargs["port"]
        if port == 5001:
            raise BridgeError("startup failed")
        return SimpleNamespace(close=lambda: closed.append(port))
    monkeypatch.setattr(matlab_bridge, "MatlabBridge", bridge)
    with pytest.raises(BridgeError, match="startup failed"):
        build_controllers(["UAV1", "UAV2", "UAV3"], "model.mat", "", "planner", 5000, False, tmp_path)
    assert sorted(closed) == [5000, 5002]


def test_partial_gazebo_startup_cleans_the_server(tmp_path, monkeypatch):
    from ares_gz import gazebo
    session = gazebo.GazeboSession(tmp_path / "world.sdf", tmp_path / "logs", domain_id=51)
    monkeypatch.setenv("ROS_DOMAIN_ID", "51")
    monkeypatch.setenv("GZ_PARTITION", "test")
    monkeypatch.setattr(gazebo.shutil, "which", lambda name: name)
    spawned, closed = [], []
    def spawn(name, command):
        spawned.append(name)
        if name == "bridge":
            raise OSError("bridge could not start")
    monkeypatch.setattr(session, "_spawn", spawn)
    monkeypatch.setattr(session, "close", lambda: closed.append(True))
    with pytest.raises(OSError, match="bridge could not start"):
        session.start()
    assert spawned == ["gz_server", "bridge"] and closed == [True]


@pytest.mark.parametrize("arguments,message", [
    (["--scenario", "does-not-exist"], "Unknown scenario"),
    (["--scenario", "S0", "--controller", "map-correction"], "single-drone runs only"),
    (["--scenario", "S0", "--stop-time", "nan"], "positive and a multiple"),
])
def test_bad_swarm_cli_selection_never_launches_matlab(arguments, message, monkeypatch, capsys):
    import run_swarm_tests
    def forbidden(*args, **kwargs):
        pytest.fail("MATLAB launched before CLI validation")
    monkeypatch.setattr(run_swarm_tests, "build_controllers", forbidden)
    monkeypatch.setattr(sys, "argv", ["run_swarm_tests.py", *arguments])
    with pytest.raises(SystemExit) as error:
        run_swarm_tests.main()
    assert message in str(error.value) + capsys.readouterr().err
