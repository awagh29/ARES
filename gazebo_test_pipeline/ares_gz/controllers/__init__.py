"""Controllers ("systems under test") the Gazebo runner can fly.

* ``map-temporal-cnn`` - Frozen map-temporal CNN with trajectory sampling,
  braking and goal hold by default; MATLAB guidance through the bridge.
* ``map-correction``   - Atharva's barrier/map-correction controller (Python port).
"""

from dataclasses import dataclass

from .base import Command, Controller, VehicleState

@dataclass(frozen=True)
class ControllerSpec:
    description: str
    swarm: bool = False


# Reserve new controller names here AND implement the factory branch below.
# Swarm adapters additionally need retarget/update_guidance/control/finish.
# pid.py is a tracking-loop helper, not a separately flyable controller.
CONTROLLER_SPECS = {
    "map-temporal-cnn": ControllerSpec("Frozen CNN/GRU + --guidance planner|governor|vfh", swarm=True),
    "map-correction": ControllerSpec("Known-map A* route + obstacle CBF-QP; swarm tasks re-plan onboard, no MATLAB",
                                    swarm=True),
}
CONTROLLERS = tuple(CONTROLLER_SPECS)


def describe_controllers() -> str:
    return "\n".join(f"{name}: {spec.description}; swarm={'yes' if spec.swarm else 'no'}"
                     for name, spec in CONTROLLER_SPECS.items())


def make_controller(name: str, **kwargs) -> Controller:
    if name == "map-temporal-cnn":
        from .map_temporal import MapTemporalController
        return MapTemporalController(**kwargs)
    if name == "map-correction":
        from .map_correction import MapCorrectionAdapter
        return MapCorrectionAdapter(**kwargs)
    raise ValueError(f"Unknown controller {name!r}; choose one of {CONTROLLERS}")


__all__ = ["CONTROLLERS", "CONTROLLER_SPECS", "ControllerSpec", "describe_controllers",
           "Command", "Controller", "VehicleState", "make_controller"]
