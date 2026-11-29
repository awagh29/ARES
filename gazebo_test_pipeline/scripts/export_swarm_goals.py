#!/usr/bin/env python3
"""Extract each drone's goal at every recorded control timestep (no simulator needed).

Usage: python scripts/export_swarm_goals.py <swarm-run-folder>

Writes logs/goal_states_recorded.csv. For legacy runs, goal_source identifies
altitude/velocity reconstructed from the fixed-altitude swarm configuration.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ares_gz.swarm.goal_logging import export_recorded_goals  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    path, count = export_recorded_goals(args.run_dir)
    print(f"Wrote {count} drone-timestep rows to {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
