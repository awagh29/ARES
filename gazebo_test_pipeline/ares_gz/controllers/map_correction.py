"""Atharva's map-correction controller (Python port of src/+ares/+navigation)."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np


from ..navigation import MapCorrectionController, plan_path, validate_options
from ..navigation.geometry import segment_free
from ..navigation.options import NavigationOptions
from ..scene import SceneMap
from .base import Command, Controller, VehicleState

# here the swarm runner, hub radio and gazebo scans all run at 10 Hz LiDAR rate
SWARM_GUIDANCE_PERIOD_S = 0.1

def _is_multiple(value: float, period: float) -> bool:
    return abs(value/period - round(value/period)) < 1e-6


class MapCorrectionAdapter(Controller):
    name = "map-correction"
    tick_s = 0.05
    guidance_period_s = 0.05

    def __init__(self, scene: SceneMap, planner=plan_path):
        self.scene = scene
        self.planner = planner # this has (scene, options) for tests
        self.velocity_filter = None #this is set by swarm runner
        self.controller: MapCorrectionController | None = None
        self._reset_swarm_state()
        
    def _reset_swarm_state(self) -> None:
        self.guidance: dict = {"reconstruction_used": False}
        self.terminal = False
        self.last_error: str | None=None
        self.reconstruction_ticks = 0
        self.guidance_ticks = 0
        self.latest_points = None
        self.latest_available = True
        self.held: Command | None = None
        self.stats = {"retargets": 0, "retarget_rejections": 0, "replans_from_route_waypoint": 0,
                      "barrier_ticks": 0, "barrier_infeasible_ticks": 0, "barrier_min_h_m": math.inf}
        

    def start(self, options: NavigationOptions, route_hint=None) -> dict:
        if planned_here: # here the swarm runner does not plan, each drone plans its own start
            route_hint = self.planner(self.scene, options).WaypointsNedM
        
        self.controller = MapCorrectionController(self.scene, options, route_hint)
        self._reset_swarm_state()
        return  {"route_ned": [list(map(float, row)) for row in route_hint],
                "route_planned_by": "adapter (A*)" if planned_here else "runner"}
        

    def step(self, state: VehicleState, lidar_available: bool, points_matlab_order) -> Command:
        out = self.controller.step(points_matlab_order if lidar_available else None, state.position_ned,
                                   state.velocity_ned, state.euler_zyx, lidar_available, state.time_s)
        return self._command(out, stop=out.stop)
    
    # Swarm Interface
    
    def is_guidance_tick(self, time_s: float) -> bool:
        return _is_multiple(time_s, SWARM_GUIDANCE_PERIOD_S)
    
    def retarget(self, state: VehicleState, goal_ned) -> bool:
        goal = np.asarray(goal_ned, dtype=float).reshape(3)
        position = np.asarray(state.position_ned, dtype=float).reshape(3)
        current = self.controller.options
        try:
            start = self._planning_start(position, current)
            options = validate_options(replace(current, StartState=(*map(float, start), 0.0, 0.0, 0.0),
                                               GoalState=(*map(float, goal), 0.0, 0.0, 0.0)))
            route = np.asarray(self.planner(self.scene, options).WaypointsNedM, dtype=float)
        except ValueError as error:
            self.stats["retarget_rejections"] += 1
            self.last_error = f"retarget to {np.round(goal, 2).tolist()} rejected: {error}"[:300]
            return False
        
        if np.linalg.norm(route[0] - position) > 1e-9:
            route = np.vstack((position, route)) # fly from here to the planning start first
        self.controller.set_route(route, options)
        self.terminal = False
        self.stats["retargets"] += 1
        return True
    
    def _planning_start(self, position: np.ndarray, options: NavigationOptions) ->  np.ndarray:
        padding = options.safety_radius_m + options.PlanningExtraMarginM
        bounds = options.bounds
        
        def free(point) -> bool:
            return segment_free(point, point, self.scene.box_min, self.scene.box_max, padding, bounds)
        
        if free(position):
            return position
        route, index = self.controller.route, self.controller.index
        for candidate in [route[index], *route[index-1::-1]]:
            if free(candidate):
                self.stats["replans_from_route_waypoint"] += 1
                return candidate
        return position
    
    def update_guidance(self, state: VehicleState, lidar_available: bool, points_matlab_order) -> bool:
        self.latest_available = bool(lidar_available)
        self.latest_points = points_matlab_order if lidar_available else None
        self.guidance = {"reconstruction_used": False, "lidar_available": self.latest_available}
        self.guidance_ticks += 1
        return True
    
    def control(self, state: VehicleState) -> Command:
        t = float(state.time_s)
        if self.held is not None and not _is_multiple(t, self.controller.options.ControlSampleTimeS):
            return Command(self.held.acceleration_ned.copy(), self.held.yaw_rate_ned, goal_reached=self.terminal,
                           healthy=self.held.healthy, record={**self.held.record, "barrier_tick": 0})
        shaped = {}
        
        def swarm_filter(desired):
            shaped["desired"] = np.asarray(desired, dtype=float).copy()
            allowed = desired if self.velocity_filter is None else self.velocity_filter(t, state, desired)
            shaped["allowed"] = np.asarray(allowed, dtype=float).reshape(3)
            return shaped["allowed"]
        
        out = self.controller.step(self.latest_points if self.latest_available else None, state.position_ned,
                                   state.velocity_ned, state.euler_zyx, self.latest_available, t,
                                   desired_velocity_filter=swarm_filter)
        self.terminal = bool(out.goal_reached)
        self.stats["barrier_ticks"] += 1
        self.stats["barrier_min_h_m"] = min(self.stats["barrier_min_h_m"], float(out.info.MinimumH))
        if not out.info.Feasible:
            self.stats["barrier_infeasible_ticks"] += 1
            self.last_error = (f"barrier QP infeasible at t={t:.2f} s (min h {out.info.MinimumH:.3f} m, "
                               f"min psi1 {out.info.MinimumPsi1:.3f})")
        command = self._command(out, stop=False, extra={
            "barrier_tick": 1,
            "desired_vn": shaped["desired"][0], "desired_ve": shaped["desired"][1], "desired_vd": shaped["desired"][2],
            "allowed_vn": shaped["allowed"][0], "allowed_ve": shaped["allowed"][1], "allowed_vd": shaped["allowed"][2],
            "route_waypoints": int(self.controller.route.shape[0]),
        })
        self.held = command
        return command
    
    
    def summary_extras(self) -> dict:
        extras = dict(self.stats)
        if not math.isfinite(extras["barrier_min_h_m"]):
            extras["barrier_min_h_m"] = None
        return extras
    
    # helper funcs
    def _command(self, out, stop: bool, extra: dict | None = None) -> Command:
        record = {
            "ref_n": out.reference_ned[0], "ref_e": out.reference_ned[1], "ref_d": out.reference_ned[2],
            "nominal_n": out.nominal_ned[0], "nominal_e": out.nominal_ned[1], "nominal_d": out.nominal_ned[2],
            "filter_feasible": int(out.info.Feasible), "minimum_h": out.info.MinimumH,
            "minimum_psi1": out.info.MinimumPsi1, "waypoint_index": out.waypoint_index,
            "measured_points": out.measured_point_count,
        }
        
        record.update(extra or {})
        return Command(out.acceleration_ned, out.yaw_rate, stop=stop, goal_reached=out.goal_reached,
                       healthy=out.info.Feasible, record=record)
