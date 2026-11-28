# Running the Gazebo test pipeline

How to set up and run the single-drone and three-drone (swarm hub) simulations
from a Windows PC with WSL. For what the pipeline does and how runs are scored,
see [README.md](README.md).

## 1. What you need

| Item | Where | Notes |
|---|---|---|
| WSL2 with Ubuntu 26.04 | Windows | `wsl --install -d Ubuntu` in PowerShell (admin), then reboot |
| ROS 2 Lyrical | WSL Ubuntu | provides `/opt/ros/lyrical` |
| Gazebo Jetty + ROS 2 bridge | WSL Ubuntu | installed in step 2 |
| MATLAB R2026a with UAV Toolbox | Windows | the runner starts it automatically from WSL |
| Model checkpoint | `Map Temporal Sparsity Invariant CNN_Latest/best.pt` next to the `ARES` folder | set in `config/*_scenarios.yaml` (`controller.model_path`) |

## 2. One-time setup

Open **Ubuntu** from the Start menu and run:

```bash
# Gazebo Jetty, the ROS 2 <-> Gazebo bridge, video encoder, Python packages
sudo apt update
sudo apt install -y ros-lyrical-ros-gz ffmpeg python3-yaml python3-numpy python3-matplotlib python3-pil python3-pytest

# Load ROS 2 in every new terminal (skip if ~/.bashrc already has this line)
echo "source /opt/ros/lyrical/setup.bash" >> ~/.bashrc
source ~/.bashrc

# Check
gz sim --versions                      # prints 10.x (Jetty)
ros2 pkg list | grep ros_gz_bridge     # prints ros_gz_bridge
```

**Tell the pipeline where MATLAB is.** By default it starts
`/mnt/d/bin/matlab.exe`. If yours is elsewhere, add this to `~/.bashrc`:

```bash
export ARES_MATLAB="/mnt/c/Program Files/MATLAB/R2026a/bin/matlab.exe"
```

**Model export (first run with a new `best.pt` only).** MATLAB runs the CNN from
an exported `model.mat`. The pipeline creates it automatically the first time,
using a **Windows** Python that has PyTorch, NumPy and SciPy. MATLAB calls it,
so give a Windows path:

```bash
export ARES_EXPORT_PYTHON='C:\Users\<you>\anaconda3\python.exe'
```

The export is cached in `ARES/results/map_temporal_exports/` and reused while
the checkpoint is unchanged.

**Calibrate Gazebo (once per machine, ~2 min):**

```bash
cd "/mnt/c/Users/<you>/Desktop/14) CSCI-513 ARES/ARES/gazebo_test_pipeline"
python3 scripts/diagnose.py            # writes config/vehicle_calibration.json
```

If it reports a LiDAR or rendering error, rerun it with `--no-headless-rendering`.

## 3. Every session

```bash
source /opt/ros/lyrical/setup.bash     # harmless if ~/.bashrc already does it
cd "/mnt/c/Users/<you>/Desktop/14) CSCI-513 ARES/ARES/gazebo_test_pipeline"
python3 -m pytest tests -q             # ~1 min, no Gazebo; should end "37 passed"
python3 scripts/bridge_smoke.py --mode intermittent --seconds 20   # MATLAB link check, no Gazebo
```

MATLAB does not need to be open; each run starts and closes its own session.

## 4. Single-drone simulations

12 scenarios (S0 to S5, with light/medium/strong wind) × 3 starts × seeds.

| Start | North, East (m) | Location |
|---|---|---|
| W1 | 15, 0 | west edge, between buildings |
| W2 | 25, 0 | north-west |
| M1 | 15, 10 | mid-map, 7 m gap between two buildings |

All starts are at 7 m altitude and fly to the goal (30, 35).

```bash
python3 run_tests.py --list                                   # scenario and start ids
python3 run_tests.py --scenario S0 --start M1 --seed 1 --gui  # one flight, watch it in Gazebo
python3 run_tests.py --scenario S2 --seeds 1 --video          # one scenario, all starts, with videos
python3 run_tests.py --scenario S3 S4 --seeds 1-3             # a subset
python3 run_tests.py --all --workers 3 --video                # full campaign (108 flights)
```

| Option | Effect |
|---|---|
| `--scenario S1 S4` | scenario ids or prefixes |
| `--start W1 M1` | only these starts (default: all) |
| `--seed 1` / `--seeds 1-3` / `--seeds 1,4,513` | outage schedule and wind realisation |
| `--workers N` | N flights in parallel, each with its own Gazebo and MATLAB (2 is safe on 16 GB RAM, 3 is the practical maximum) |
| `--guidance planner\|governor\|vfh` | planner + braking governor (default), VFH + governor, or the legacy VFH |
| `--model PATH` | another `best.pt` or `model.mat` |
| `--controller map-correction` | the barrier/map-correction controller instead of the CNN |
| `--campaign NAME` | results sub-folder name |
| `--gui` | also open the Gazebo window |
| `--video` | render replay videos after each flight |

## 5. Three-drone (swarm hub) simulations

13 missions: S0 control, S1 intermittent (independent and simultaneous), S2
blackout on UAV2, and S3/S4/S5 with light, medium and strong gusts. Each
mission lasts up to 180 s of simulated time and takes 15 to 25 minutes to run.

| Drone | Start (N, E) | Rendezvous slot |
|---|---|---|
| UAV1 | 0, 15 | 30, 35 |
| UAV2 | 4, 19 | 30, 29 |
| UAV3 | 15, 10 | 24, 35 |

All drones fly at 7 m altitude. At rendezvous the hub reassigns the slots by distance.

```bash
python3 run_swarm_tests.py --list
python3 scripts/swarm_dry_run.py --scenario S2_blackout       # hub logic only, no Gazebo/MATLAB, seconds
python3 run_swarm_tests.py --scenario S2 --video              # one mission with videos
python3 run_swarm_tests.py --all --video                      # all 13 missions (~4 h)
```

| Option | Effect |
|---|---|
| `--scenario S2 S5` | mission ids or prefixes |
| `--seeds 1,2,3` | seeds |
| `--comms ideal\|nominal\|lossy` | radio: none, 50 ms / 2% loss (default), 100 ms / 15% loss |
| `--lidar-source raycast` | faster: LiDAR computed from the map instead of rendered by Gazebo; physics is still Gazebo |
| `--guidance`, `--model`, `--campaign`, `--gui`, `--video` | as for single-drone |
| `--port 50655` | first MATLAB bridge port (one per drone); change it if a port is busy |

## 6. Results and videos

From Windows Explorer:

```text
ARES\gazebo_test_pipeline\results\single_drone_map-temporal-cnn_planner\
ARES\gazebo_test_pipeline\results\swarm_map-temporal-cnn_planner\
```

- **`REPORT.md`:** pass/fail table for the campaign. **`all_runs.csv`:** the same data for spreadsheets.
- **`videos/<experiment>/PASSED|FAILED/`:** overview and top-down replays, sorted automatically.
- **Per run:**
  - `summary.json` (score), `control.csv` (every tick), `manifest.json` (all inputs).
  - Swarm runs only: `hub_events.json` (every hub decision with its reason), `trust.csv` and `swarm_map.png`.

```bash
python3 scripts/replay.py results/<campaign>                  # render videos for runs that have none
python3 scripts/replay.py results/<campaign> --organize       # re-sort videos into PASSED/FAILED
python3 run_tests.py --report results/<campaign>              # rebuild a single-drone report
python3 run_swarm_tests.py --report results/<campaign>        # rebuild a swarm report
```

`results/` is git-ignored, so nothing there is committed.

## 7. Troubleshooting

| Symptom | Fix |
|---|---|
| Stopping a run | Ctrl+C in the Ubuntu terminal |
| Next run hangs after a crash | `pkill -f gz-sim-main; pkill -f parameter_bridge`, and close leftover MATLAB windows on Windows |
| `matlab.exe` not found | set `ARES_MATLAB` (section 2) |
| Model export fails | set `ARES_EXPORT_PYTHON` to a Windows Python with torch, numpy and scipy |
| LiDAR / rendering error | add `--no-headless-rendering` |
| MATLAB bridge port in use | pass another `--port` |
| Runs very slow | run one campaign at a time, keep the PC plugged in and awake, try `--lidar-source raycast` for swarm runs |
