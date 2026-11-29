# ARES ROS 2 / Gazebo experiments

Run the single-drone and three-drone experiments on this Windows PC using
**Ubuntu 24.04 in WSL 2, ROS 2 Jazzy and Gazebo Harmonic**. Gazebo supplies
rigid-body/rotor physics and LiDAR; Windows MATLAB supplies the frozen
map-temporal reconstruction and the existing navigation classes.

The default is `map-temporal-cnn --guidance planner`: trajectory sampling,
observed-route stall recovery, braking-aware speed control and terminal goal
hold. **CBF is disabled by default**, including in the swarm.

For CARC batch runs, use the [CARC launchers and instructions](carc/README.md).
They submit planner-only arrays covering all YAML scenarios/starts/seeds and
archive every generated result MP4 under
`/scratch1/awagh/ares-training/results/sim_results/PASSED/` or `FAILED/`.

## 1. Local setup

From **Windows PowerShell**, in this checkout:

```powershell
cd A:\Projects\ARES\gazebo_test_pipeline
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\setup_windows.ps1
wsl -d Ubuntu-24.04 -u ares
```

The script creates a separate `Ubuntu-24.04` distribution if needed, installs
ROS/Gazebo, NumPy/SciPy, PyYAML, Matplotlib, pytest and ffmpeg, and creates an
unprivileged Linux account `ares`. It preserves other WSL distributions and
does not change the Windows default distribution. If Windows requests a restart
while enabling WSL, restart and rerun setup. Administrative changes can be made
with `wsl -d Ubuntu-24.04 -u root`; no Linux password is stored by the installer.

In **each Ubuntu terminal**, load the environment:

```bash
cd /mnt/a/Projects/ARES/gazebo_test_pipeline
source scripts/ares_env.sh
python3 scripts/check_setup.py
python3 -m pytest tests -q
python3 scripts/bridge_smoke.py --mode intermittent --seconds 5 --guidance planner
python3 scripts/diagnose.py
```

`check_setup.py` checks executables, ROS interfaces, the model checksum and MATLAB
discovery. The bridge smoke test uses a point mass and map ray casts; it does
not validate Gazebo physics. `diagnose.py` checks actual Gazebo hover, command
frame, velocity response, external force and LiDAR beam ordering/ranges, then
writes `config/vehicle_calibration.json`. Recalibrate on each PC/install; a failed
calibration is rejected by the flight runner.

`ares_env.sh` selects Cyclone DDS with unicast loopback discovery from
`config/cyclonedds_local.xml`. This fixes the default transport's discovery
timeouts on this Windows/WSL network. ROS experiment nodes stay within this WSL
machine; swarm radio delay/loss is simulated by the hub. Other-machine ROS nodes
would require a different DDS configuration. Diagnostic logs are retained in
`results/diagnostics/`.

If headless EGL rendering is unavailable, use WSLg:

```bash
python3 scripts/diagnose.py --no-headless-rendering
# This flag is also available on run_tests.py and run_swarm_tests.py.
```

MATLAB is discovered automatically, including this PC's
`C:/Program Files/MATLAB/R2026a/bin/matlab.exe`. It needs the toolboxes used by
`src/+ares/+mapTemporal`, including UAV Toolbox. An optional override is:

```bash
export ARES_MATLAB='/mnt/c/Program Files/MATLAB/R2026a/bin/matlab.exe'
```

The runner starts MATLAB once per single-drone worker, or once per drone in the
swarm. The TCP bridge uses WSL's Windows-localhost forwarding. Logs are under
`results/matlab_bridge_worker0.log` or `results/matlab_bridge_UAV1.log` etc.
`--manual-matlab` prints a connection command instead of launching MATLAB.
Simulation time differs from wall time: MATLAB inference can be slower than
the 10 Hz guidance period, so these lock-step tests do not prove real-time flight.

Installation references: [Gazebo / ROS pairing](https://gazebosim.org/docs/harmonic/ros_installation/),
[ROS 2 Jazzy](https://docs.ros.org/en/jazzy/Installation/Ubuntu-Install-Debs.html),
[Microsoft WSL](https://learn.microsoft.com/en-us/windows/wsl/install).

## 2. Frozen model and controller selection

Both scenario YAML files pin the same **epoch 42** native MATLAB export:

```text
ARES/results/map_temporal_exports/1365f14332f75a454137/model.mat
SHA-256: 55d9c804ff2ef84adb65c3d23e337cdfc278ae8bd8cb138b529cb26b9c04ef0b
Source checkpoint SHA-256: 4ee32b8df900d959b7afc91e82a35c597cd7d1db47d06d4163c5c04231178e1c
```

Weights/results are git-ignored. On another PC, copy the complete export folder
to this path (or select its new path with `--model`); the setup script installs
the runtime, not the private model artifact.

The runner checks the file checksum, and MATLAB validates native inference
parity when loading it. No training or weight updates occur. Healthy scans pass
through; the CNN/GRU reconstruction is selected during injected outages. The
model's map prior is retained. The planner and its route memory consume the
**selected scan**, not Gazebo ground-truth building boxes. Ground truth is used
separately for scoring and sensor validation.

```text
Gazebo odometry + organized LiDAR (WSL)
  -> fault injection / NED and beam-order conversion (Python)
  -> frozen reconstruction / selected scan (Windows MATLAB, 10 Hz)
  -> TrajectoryPlanner + ObservedRouteGuide + SpeedGovernor + GoalHoldReference
  -> velocity / attitude PID cascade (Python, 100 Hz)
  -> calibrated velocity command -> Gazebo rotor / rigid-body physics (1 kHz)
```

`matlab/runGuidanceBridge.m` calls the same `ares.mapTemporal` classes as the
MATLAB experiment. Candidate trajectories include response delay, acceleration
and stopping tails; stall recovery can temporarily move away from the goal to
find observed free space. Planner/governor diagnostics go into `control.csv`;
manifests record model and controller-source hashes. Reusing guidance does not
establish plant parity or real-time performance.

```bash
python3 run_tests.py --list-controllers
python3 run_swarm_tests.py --list-controllers
```

- `--controller map-temporal-cnn --guidance planner`: default; frozen model,
  trajectory sampling/stall recovery, braking and goal hold; no obstacle CBF.
- `--controller map-temporal-cnn --guidance governor`: VFH with braking and goal hold.
- `--controller map-temporal-cnn --guidance vfh`: VFH/PID comparison with goal hold.
- `--controller map-correction`: separate known-map/barrier controller ported
  from `ares.navigation`. **Uses CBF**, single-drone only. Swarm selection rejects
  it until a retargeting adapter is implemented.

`ares_gz/controllers/pid.py` is a tracking helper, not a navigation controller.
To reserve/add a type, register it in `CONTROLLER_SPECS` and `make_controller()`
in `ares_gz/controllers/__init__.py`, and implement `Controller` from `base.py`.
Set `swarm=True` only after implementing the swarm's `retarget`,
`update_guidance`, `control` and `finish` interface.

To intentionally choose another frozen artifact, use `--model`. Windows and WSL
absolute paths work; relative model paths start at the ARES root:

```bash
python3 run_tests.py --scenario S0_baseline --start W1 --seed 513 \
  --controller map-temporal-cnn --guidance planner \
  --model 'A:/Projects/ARES/results/map_temporal_exports/1365f14332f75a454137/model.mat' \
  --model-sha256 55d9c804ff2ef84adb65c3d23e337cdfc278ae8bd8cb138b529cb26b9c04ef0b
```

An explicit `--model` replaces the YAML pin; add `--model-sha256` to pin that
choice. Native `.mat` inference needs no PyTorch installation. A `.pt` can reuse
an export with matching checkpoint/export hashes; a new export needs a Windows
Python with torch, NumPy and SciPy selected by `ARES_EXPORT_PYTHON`. Prefer the
supplied validated `.mat` for these experiments.

## 3. Single-drone commands

Use the sourced **Ubuntu terminal**. W1 is NED `[15, 0, -7]`, W2 is
`[25, 0, -7]`, and the goal is `[30, 35, -7]` metres. The limit is 60 simulation
seconds. First try one flight:

```bash
python3 run_tests.py --scenario S0_baseline --start W1 --seed 513 --controller map-temporal-cnn --guidance planner --workers 1 --campaign local_baseline
```

Each requested experiment, from both starts with the same frozen model and seed:

```bash
# 0. Healthy LiDAR, calm (control)
python3 run_tests.py --scenario S0_baseline --start W1 W2 --seed 513 --controller map-temporal-cnn --guidance planner

# 1. Intermittent LiDAR: five seeded outages
python3 run_tests.py --scenario S1_intermittent --start W1 W2 --seed 513 --controller map-temporal-cnn --guidance planner

# 2. Complete LiDAR blackout from the start
python3 run_tests.py --scenario S2_blackout --start W1 W2 --seed 513 --controller map-temporal-cnn --guidance planner

# 3. Wind gusts, healthy LiDAR: light / medium / strong
python3 run_tests.py --scenario S3 --start W1 W2 --seed 513 --controller map-temporal-cnn --guidance planner

# 4. Wind gusts + intermittent LiDAR: all three levels
python3 run_tests.py --scenario S4 --start W1 W2 --seed 513 --controller map-temporal-cnn --guidance planner

# 5. Wind gusts + complete blackout: all three levels
python3 run_tests.py --scenario S5 --start W1 W2 --seed 513 --controller map-temporal-cnn --guidance planner
```

`S3`, `S4`, `S5` select prefixes. For one wind level, use the full ID, e.g.
`S3_gusts_light`, `S4_gusts_medium_intermittent` or `S5_gusts_strong_blackout`.
`--list` prints all **12** IDs. Mean/gust/turbulence settings are 1/3/0.3 m/s for
light, 2/6/0.6 for medium and 3/8/0.9 for strong (a limit test). Combined wind can
exceed the gust-peak parameter; realizations are recorded per run.

```bash
python3 run_tests.py --list
python3 run_tests.py --all --start W1 W2 --seed 513 --controller map-temporal-cnn --guidance planner --workers 1 --campaign local_all_planner
python3 run_tests.py --scenario S1 S4 --start W1 --seeds 1-3 --controller map-temporal-cnn --guidance planner
```

Without `--seed`/`--seeds`, YAML seeds are used. Calm healthy/blackout scenarios
use at most the first two seeds because their injected inputs contain no
randomness. Lock-step removes dependence on MATLAB compute speed, but message
delivery, rendering and physics can still vary. Start with `--workers 1`; every
additional worker starts another MATLAB/Gazebo pair and ROS domain. `--gui`
opens Gazebo and requires one worker.

Compare guidance while keeping the model, start and seed fixed:

```bash
python3 run_tests.py --scenario S1_intermittent --start W1 --seed 513 --controller map-temporal-cnn --guidance vfh --campaign compare_vfh
python3 run_tests.py --scenario S1_intermittent --start W1 --seed 513 --controller map-temporal-cnn --guidance governor --campaign compare_governor
python3 run_tests.py --scenario S1_intermittent --start W1 --seed 513 --controller map-temporal-cnn --guidance planner --campaign compare_planner
```

A pass requires terminal position error <=0.35 m, speed error <=0.25 m/s,
surface clearance >=1.0 m throughout, altitude within the configured band,
no crash/controller error, and reconstruction selection matching availability.
Clearance uses signed 3D building-box distance minus the configured 0.1 m vehicle
radius at received native-rate odometry samples. Straight-line route deviation
is diagnostic, not a pass rule.

## 4. Three-drone commands and hub

The swarm uses one Gazebo world and three MATLAB guidance sessions. The hub
shares trusted measured scans, allocates exploration/frontier tasks, confirms
victims and assigns rendezvous slots. Its trust model slows/reassigns drones
during failures; a long blackout quarantines the faulty drone and eventually
gives it a slow return task. Radio profiles: `ideal`, `nominal`, `lossy`.

`--separation-filter none` keeps pairwise CBF out. Hub hold/speed caps still
apply, and separation is still measured against 3 m. This mode provides no
guaranteed pair separation. The teammate's existing filter is an explicit
`--separation-filter cbf` comparison, recorded in manifests/reports.

```bash
python3 run_swarm_tests.py --list

# Short integration check: three MATLAB sessions + Gazebo, not a completed mission
python3 run_swarm_tests.py --scenario S0_baseline --seeds 513 --controller map-temporal-cnn --guidance planner --separation-filter none --stop-time 5 --campaign local_swarm_smoke

# 0. Healthy LiDAR, calm
python3 run_swarm_tests.py --scenario S0_baseline --seeds 513 --controller map-temporal-cnn --guidance planner --separation-filter none

# 1a. Independent intermittent failures on all drones
python3 run_swarm_tests.py --scenario S1_intermittent --seeds 513 --controller map-temporal-cnn --guidance planner --separation-filter none

# 1b. Simultaneous intermittent failures
python3 run_swarm_tests.py --scenario S1_intermittent_simultaneous --seeds 513 --controller map-temporal-cnn --guidance planner --separation-filter none

# 2. Complete blackout on UAV2; the others retain healthy LiDAR
python3 run_swarm_tests.py --scenario S2_blackout --seeds 513 --controller map-temporal-cnn --guidance planner --separation-filter none

# 3. Healthy LiDAR + light / medium / strong gusts
python3 run_swarm_tests.py --scenario S3 --seeds 513 --controller map-temporal-cnn --guidance planner --separation-filter none

# 4. Intermittent failures + all gust levels
python3 run_swarm_tests.py --scenario S4 --seeds 513 --controller map-temporal-cnn --guidance planner --separation-filter none

# 5. UAV2 blackout + all gust levels
python3 run_swarm_tests.py --scenario S5 --seeds 513 --controller map-temporal-cnn --guidance planner --separation-filter none

# All 13 swarm scenarios
python3 run_swarm_tests.py --all --seeds 513 --controller map-temporal-cnn --guidance planner --separation-filter none --campaign local_swarm_planner_none
```

Full IDs select one variant; `--scenario S1` selects both intermittent variants.
Swarm seeds use comma-separated `--seeds 1,2,3` (single-drone also accepts ranges).
The swarm limit is 180 simulation seconds; outages span the first 80 s.
`--comms lossy` stresses the radio.
Both runners accept `--stop-time` for bounded setup checks. Truncated runs can
fail completion by design; do not mix them into full-duration comparisons.

Default `--lidar-source gazebo` uses rendered clouds. Optional
`--lidar-source raycast` uses Python ray casts of buildings and other drones
while retaining Gazebo physics; report these separately from rendered-sensor
experiments. A hub-only check, without MATLAB or Gazebo physics:

```bash
python3 scripts/swarm_dry_run.py --scenario S2_blackout --seed 513 --separation-filter none
```

Swarm success requires no crash/pipeline error, measured pair separation >=3 m,
building clearance for non-quarantined drones, active drones at rendezvous, and
all configured victims confirmed. Inspect hub/per-drone logs before attributing
a failed coordination score to reconstruction. Swarm task retargeting currently
rebuilds MATLAB mission objects, including temporal history.

## 5. Evidence, replay and troubleshooting

Single-drone paths are
`results/<campaign>/<scenario>/<start>/seed####_<id>/`, containing `manifest.json`,
`summary.json`, `control.csv`, `odometry_ned.csv`, `world.sdf` and `logs/`.
Swarm paths omit `<start>` and add `hub_events.json`, `trust.csv`, `swarm_map.png`
and `drones/<UAV>/control.csv`. Results are git-ignored. Campaign reports include
CSV scores and plots. Check `mission_success`, `termination_reason`, `error`,
minimum clearance and final errors in the summaries.

```bash
python3 run_tests.py --report results/local_all_planner
python3 run_swarm_tests.py --report results/local_swarm_planner_none
python3 scripts/replay.py results/local_baseline
python3 run_tests.py --scenario S1_intermittent --start W1 --seed 513 --controller map-temporal-cnn --guidance planner --video
```

`--video` renders recorded poses after flight instead of re-simulating them.
It writes `replay_overview.mp4` and `replay_top.mp4` plus campaign `videos/`
copies. Use replay for a smooth view; live Gazebo pauses while MATLAB computes.
`scripts/replay.py <run-folder> --watch` opens a Gazebo replay window.

For `pipeline-error`, inspect `logs/bridge.log`, `gz_server.log` and the MATLAB
worker log before interpreting navigation scores. For missing ROS executables,
source `scripts/ares_env.sh`. For rendering failures, retry calibration/flights
with `--no-headless-rendering`. Run one campaign at a time unless you explicitly
isolate its MATLAB ports and ROS domains; `--workers` handles isolation within
a single-drone campaign. A checksum failure requires choosing the intended model rather
than silently accepting another checkpoint.

The 1.5 kg X3-style Gazebo quad has different dynamics/inner control from the
MATLAB plant. Calibration measures the command interface, not plant parity.
Wind is body drag, without rotor/wind aerodynamics. Model parity validates the
network calculation; Gazebo calibration independently checks scan shape/order,
orientation and range agreement. The healthy t=0 scan is a map ray cast because
Gazebo publishes after the first physics step; later scans use the selected source.

When the separate `ares.navigation` Python port changes, refresh its fixtures
in Windows MATLAB and rerun the parity tests in Ubuntu:

```matlab
cd('A:/Projects/ARES');
addpath('gazebo_test_pipeline/matlab');
exportParityFixtures();
```

```bash
python3 -m pytest tests/test_parity.py -q
```

## 6. Local verification (2026-11-28)

Verified on this PC with ROS 2 Jazzy, Gazebo 8.15.0, Windows MATLAB R2026a,
the pinned epoch-42 model and `--guidance planner`. The Windows installer also
completed a successful repeat run. All **53 Python tests passed**. Gazebo
calibration passed all five checks; LiDAR hit agreement was 99.944% with
5.32 mm median range error. MATLAB native inference parity had 3.34e-6 m maximum
error. Model and source-checkpoint checksums remained unchanged.

Full flights from **W1, seed 513**, all passed the goal/rest/clearance criteria:

- `S0_baseline`: 31.5 s arrival; 1.567 m minimum clearance.
- `S1_intermittent`: 31.2 s; 1.562 m; all five outages exercised (66 reconstructed scans).
- `S2_blackout`: 31.5 s; 1.646 m; 316 reconstructed scans from a cold blackout.
- `S3_gusts_light`: 31.6 s; 1.724 m.

Three-drone `S0_baseline` and `S2_blackout` each completed a **5 s integration
check** with rendered Gazebo LiDAR and `--separation-filter none`. Both had no
pipeline error/crash or missed scans; minimum pair distances were 5.657 m and
5.292 m. UAV2 reconstructed all 51 blackout guidance scans. Their mission scores
are **failures for incomplete rendezvous/victim search at the short time limit**,
not full swarm mission passes.

Evidence is under `results/local_setup_validation_20261128/` (`REPORT.md`,
`all_runs.csv`, plots, `unit_tests.xml`, `setup_checks.json`, per-run logs) and
`results/local_setup_swarm_smoke_20261128/`. W2, medium/strong wind, combined
wind/fault cases and full-duration swarm completion have not been validated in
this local setup pass. Use the commands above for that wider campaign; these
few flights do not establish a success rate across the whole matrix.

## Source locations

- `config/*_scenarios.yaml`: model pin, mission, starts, fault/wind scenarios.
- `ares_gz/controllers/`: registry, CNN MATLAB adapter/PID, map-correction adapter.
- `matlab/runGuidanceBridge.m`: existing map-temporal classes and swarm retargeting.
- `ares_gz/matlab_bridge.py`, `model_artifact.py`: MATLAB discovery, TCP and integrity.
- `ares_gz/gazebo.py`, `world.py`, `run.py`: ROS bridge, physics and single-drone runner.
- `ares_gz/swarm/`: hub, radio, mapping, trust, task allocation, agents and runner.
- `scripts/setup_windows.ps1`, `setup_ros2_ubuntu.sh`, `ares_env.sh`: installation/environment.
- `scripts/check_setup.py`, `diagnose.py`, `bridge_smoke.py`: setup/sensor/bridge checks.
- `tests/`: MATLAB-reference parity and Python checks; unit tests alone do not prove flight success.
