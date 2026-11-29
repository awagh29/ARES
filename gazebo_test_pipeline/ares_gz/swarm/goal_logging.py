"""Per-control-tick mission goals, distinct from local guidance references."""

from __future__ import annotations

import csv
import heapq
import json
from contextlib import ExitStack
from pathlib import Path


GOAL_STATE_FIELDS = ("goal_n", "goal_e", "goal_d", "goal_vn", "goal_ve", "goal_vd")
GOAL_LOG_FIELDS = (
    "time_s", "drone", *GOAL_STATE_FIELDS, "goal_source", "guidance_tick",
    "agent_mode", "hub_mode", "task", "task_kind", "agent_holding",
    "downlink_time_s", "downlink_seq", "requested_goal_n", "requested_goal_e", "requested_goal_d",
    "retarget_status", "retarget_goal_n", "retarget_goal_e", "retarget_goal_d", "retarget_error",
)


def goal_record(agent, initial_goal_state, time_s: float, guidance_tick: bool,
                attempted_goal=None, retarget_status: str = "", retarget_error: str = "") -> dict:
    """Snapshot after guidance and downlink delivery, without changing agent state.

    MATLAB starts with GoalState even while the agent is WAITING. Successful
    retargets replace its position and set terminal velocity to zero. A newly
    delivered downlink may differ from the goal attempted earlier in this tick.
    """
    loaded = agent.goal_ned
    state = list(initial_goal_state) if loaded is None else [*loaded, 0.0, 0.0, 0.0]
    downlink = agent.downlink
    requested = downlink.target_ned if downlink is not None else None
    record = dict(zip(GOAL_STATE_FIELDS, state))
    record.update(
        time_s=time_s, drone=agent.drone, goal_source="initial" if loaded is None else "retarget",
        guidance_tick=int(guidance_tick), agent_mode=agent.mode(time_s),
        hub_mode=downlink.mode if downlink is not None else "",
        task=downlink.task_id if downlink is not None else "",
        task_kind=downlink.task_kind if downlink is not None else "",
        agent_holding=int(agent.holding(time_s) or (downlink is not None and downlink.speed_cap <= 0)),
        downlink_time_s=downlink.time_s if downlink is not None else "",
        downlink_seq=downlink.seq if downlink is not None else "",
        retarget_status=retarget_status, retarget_error=retarget_error,
    )
    for prefix, goal in (("requested_goal", requested), ("retarget_goal", attempted_goal)):
        record.update({f"{prefix}_{axis}": goal[i] if goal is not None else ""
                       for i, axis in enumerate(("n", "e", "d"))})
    return record


def export_recorded_goals(run_dir: Path) -> tuple[Path, int]:
    """Export existing control CSVs; label values inferred for legacy runs.

    Older swarm runs recorded only accepted goal N/E. Their generated targets
    all used hub.altitude_down and zero terminal velocity. Before the first
    accepted target, MATLAB held the manifest's initial GoalState. Requested
    targets and retarget failures cannot be recovered from these older files.
    """
    manifest = json.loads((run_dir / "manifest.json").read_text())
    controls = sorted((run_dir / "drones").glob("*/control.csv"))
    if not controls:
        raise ValueError(f"No drone control.csv files under {run_dir}")
    path = run_dir / "logs" / "goal_states_recorded.csv"
    fields = ("time_s", "drone", *GOAL_STATE_FIELDS, "goal_source", "goal_changed",
              "agent_mode", "hub_mode", "task", "task_kind", "goal_hold",
              "ref_n", "ref_e", "ref_d", "planner_target_n", "planner_target_e", "planner_target_d")

    def records(drone, reader):
        previous = None
        for row in reader:
            if all(row.get(key, "") != "" for key in GOAL_STATE_FIELDS):
                state = [float(row[key]) for key in GOAL_STATE_FIELDS]
                source = "control"
            elif row.get("goal_n", "") != "" and row.get("goal_e", "") != "":
                state = [float(row["goal_n"]), float(row["goal_e"]),
                         float(manifest["hub"]["altitude_down"]), 0.0, 0.0, 0.0]
                source = "control-ne+manifest-altitude+zero-velocity"
            else:
                state = [float(value) for value in manifest["options"][drone]["GoalState"]]
                source = "manifest-initial"
            record = {key: row.get(key, "") for key in fields}
            record.update(zip(GOAL_STATE_FIELDS, state))
            record.update(time_s=float(row["time_s"]), drone=drone, goal_source=source,
                          goal_changed=int(previous is not None and state != previous))
            previous = state
            yield record

    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with ExitStack() as stack:
        streams = [records(control.parent.name, csv.DictReader(stack.enter_context(control.open(newline=""))))
                   for control in controls]
        output = stack.enter_context(path.open("w", newline=""))
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        for record in heapq.merge(*streams, key=lambda row: (row["time_s"], row["drone"])):
            writer.writerow(record)
            count += 1
    return path, count
