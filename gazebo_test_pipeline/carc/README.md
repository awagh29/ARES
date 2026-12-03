# CARC Gazebo campaigns (frozen model, planner only)

Two launchers run the complete YAML experiment matrices:

- `run_single_uav.sh`: 12 scenarios x 3 starts (W1, W2, M1) x 3 seeds = **108 missions**.
- `run_swarm.sh`: 13 scenarios x the configured seed/radio profile = **13 three-drone missions**.

Both default to `map-temporal-cnn --guidance planner`, rendered Gazebo LiDAR and
**no CBF**. They include calm, intermittent, complete blackout, all three wind
levels and combined wind/fault scenarios. Swarm also includes simultaneous
intermittent failures. The single-drone launcher deliberately runs all three
YAML seeds even for calm cases; it does not deduplicate them.

One array task handles one scenario and guidance mode, running its seeds/starts
sequentially. Default concurrency is one task per array. Single-drone tasks
request 8 CPUs/32 GB, swarm tasks 16 CPUs/64 GB; both request one GPU for
Gazebo rendering and eight hours. MATLAB inference remains native CPU inference.
`run_ares_gazebo.slurm` is the shared batch worker, separate from the training job.

## Runtime and frozen artifact

CARC uses Rocky Linux; ROS 2 Jazzy/Gazebo Harmonic need the supplied Ubuntu 24.04
container. MATLAB runs **on the compute-node host**, through CARC's licensed
module, and connects over loopback to the container's Python runner. MATLAB is
not copied into the image. WSL, Windows MATLAB paths and PyTorch training are not
used on CARC.

On the CARC login node, with the repository at `/scratch1/awagh/ARES`:

```bash
cd /scratch1/awagh/ARES
module load conda
conda activate /scratch1/awagh/conda-envs/ares-map-temporal
python -m pip install -r gazebo_test_pipeline/carc/requirements.txt
export ARES_CARC_PYTHON="$(command -v python)"

module spider matlab
module spider apptainer
export ARES_MATLAB_MODULE=matlab/2025b
export ARES_APPTAINER_MODULE=apptainer/1.5.5
export ARES_GZ_IMAGE=/scratch1/awagh/ares-gazebo/runtime/jazzy-harmonic.sif
```

These module versions match the available CARC module list. The bridge was
validated locally on Windows R2026a; R2025b on CARC still requires an allocated
compatibility/smoke check. `createGuidanceFollower.m` omits the R2026a-only
`InterpolateYaw` property on releases where yaw interpolation is always enabled.
The frozen model and ROS/Gazebo image do not need rebuilding for this change.
Use `checkGuidanceCompatibility` from `gazebo_test_pipeline/matlab` on a compute
node before the smoke campaigns. It checks the actual follower outputs and
frozen-model parity. Native Linux toolbox/license compatibility is also checked
when the bridge initializes. If needed, set `ARES_MATLAB` to a native Linux `matlab`
executable. Default module names are configurable above. The host-side launcher
requires Python 3.10+ and PyYAML; the existing training Conda environment can supply
them. Batch jobs retain the absolute Python executable from submission time.

Copy the **existing validated native export**, including `model.mat`, to
`/scratch1/awagh/ARES/results/map_temporal_exports/1365f14332f75a454137/`.
It is git-ignored. From Windows PowerShell, after creating the remote parent
directory:

```powershell
scp -r A:/Projects/ARES/results/map_temporal_exports/1365f14332f75a454137 awagh@hpc-transfer1.usc.edu:/scratch1/awagh/ARES/results/map_temporal_exports/
```

The expected model SHA-256 is
`55d9c804ff2ef84adb65c3d23e337cdfc278ae8bd8cb138b529cb26b9c04ef0b`
(epoch 42). A new export can have different file bytes; do not silently replace
the pin. `--model /absolute/model.mat --model-sha256 HASH` intentionally selects
another frozen native artifact. No model fitting or checkpoint export occurs in
these batch experiments.

## Build the ROS/Gazebo SIF once

Build on an allocated compute node, following your project's account rules:

```bash
salloc --partition=main --nodes=1 --ntasks=1 --cpus-per-task=4 --mem=16G --time=01:00:00
cd /scratch1/awagh/ARES
module load apptainer/1.5.5
mkdir -p /scratch1/awagh/ares-gazebo/runtime
apptainer build /scratch1/awagh/ares-gazebo/runtime/jazzy-harmonic.sif gazebo_test_pipeline/carc/Apptainer.def
exit
```

If the local Apptainer configuration requires it, add `--fakeroot` to the build.
An alternative when definition-file builds are unavailable is to build with
Docker locally, save/transfer the archive, then convert it on CARC:

```bash
# Local machine, repository root
docker build -t ares-gazebo:carc gazebo_test_pipeline/carc
docker save -o ares-gazebo.tar ares-gazebo:carc
# Transfer ares-gazebo.tar to scratch, then on an allocated CARC node:
apptainer build /scratch1/awagh/ares-gazebo/runtime/jazzy-harmonic.sif docker-archive:/scratch1/awagh/ares-gazebo/runtime/ares-gazebo.tar
```

Both recipes run the same `install_runtime.sh`; Docker/Apptainer images contain
ROS, Gazebo, Python dependencies, fonts, Mesa and ffmpeg. Jobs do not install
packages or require root access on CARC. NVIDIA rendering uses `apptainer --nv`;
the allocation's graphics-driver/EGL compatibility must pass `diagnose.py`.
Explicit software-rendering jobs are also supported, with their renderer
recorded in the manifest.

## Preview, smoke test, then submit all scenarios

Run these from the login node after loading the host Python environment above.
Add `--account YOUR_PROJECT` if your default CARC account is not the intended one
(`myaccount` lists your accounts).

```bash
cd /scratch1/awagh/ARES

# Save and inspect complete plans without submitting or requiring a SIF/model
bash gazebo_test_pipeline/carc/run_single_uav.sh --dry-run
bash gazebo_test_pipeline/carc/run_swarm.sh --dry-run

# Short setup checks: these truncate the mission and can FAIL completion by design
bash gazebo_test_pipeline/carc/run_single_uav.sh --scenario S0_baseline --start W1 --seeds 513 --stop-time 5
bash gazebo_test_pipeline/carc/run_swarm.sh --scenario S0_baseline --seeds 513 --stop-time 5

# Complete single-UAV campaign: every YAML scenario, start and seed, planner only
bash gazebo_test_pipeline/carc/run_single_uav.sh

# Complete three-UAV campaign: every YAML scenario, planner only, configured radio
bash gazebo_test_pipeline/carc/run_swarm.sh
```

A normal call **submits** its Slurm array. `--dry-run` only writes the source/config
snapshot, manifest and exact `sbatch` command. A preview made without a real SIF
is not runnable; call the launcher normally after preparing the runtime/artifact
to create a fully fingerprinted campaign. No job is submitted by CI or by merely
checking out these scripts.

Common overrides:

```bash
# Repeat all scenarios using three chosen seeds and at most two concurrent tasks
bash gazebo_test_pipeline/carc/run_single_uav.sh --seeds 1-3 --max-parallel 2

# A subset, or a separate radio comparison
bash gazebo_test_pipeline/carc/run_single_uav.sh --scenario S1 S2 --start W1 --seeds 513
bash gazebo_test_pipeline/carc/run_swarm.sh --comms ideal nominal lossy --seeds 1,2,3

# Optional guidance comparisons; default remains planner only
bash gazebo_test_pipeline/carc/run_single_uav.sh --guidance planner governor vfh

# CPU-only/software-rendering allocation, recorded separately
bash gazebo_test_pipeline/carc/run_single_uav.sh --partition main --gpus 0 --software-rendering
```

`--matrix`, `--image`, `--output-root`, `--cpus`, `--memory`, `--time`, `--account`
and `--max-parallel` configure the campaign/resources. Increase concurrency only
when your allocation and MATLAB license capacity permit it: each active swarm
task starts three MATLAB sessions. Loopback ROS domains/ports are leased per
node, and the whole source tree/configuration and model bytes are snapshotted
before submission so later checkout/training changes cannot alter the campaign.

## Saved results and mandatory videos

**All generated result MP4s are archived directly in:**

```text
/scratch1/awagh/ares-training/results/sim_results/PASSED/
/scratch1/awagh/ares-training/results/sim_results/FAILED/
```

Classification uses each run's `summary.json: mission_success`, not the Slurm exit
code. Both overview and top views are generated for passed and failed missions.
Names include single/swarm, guidance, radio, scenario, start, seed and unique run
ID, preventing overwrites across configurations/campaigns. MP4s are checked with
ffprobe and copied atomically with checksums. `--video-root` exists for testing or
an intentional alternate location; its default is exactly the path above.

Campaign metadata and raw results default to
`/scratch1/awagh/ares-gazebo/campaigns/<single|swarm>_<timestamp>_<id>/`:

```text
campaign.json                 complete task/case matrix, resource settings, hashes
submission.json               exact sbatch command and returned job ID
source/                       frozen controller/runner code and selected YAML
artifact/model.mat            frozen native model copy
slurm_logs/                   scheduler stdout/stderr, created before submission
tasks/task_NNN/task_status.json
tasks/task_NNN/calibration_*/  per-allocation calibration logs and numeric result
tasks/task_NNN/case_NNN/attempt_*/
  console.log, invocation.json, matlab_*.log, matlab_validation_*/
  results/run/.../             manifests, summaries, telemetry and source MP4s
  results/video_results.json   validated MP4 inventory
  results/video_archive.json   exact PASSED/FAILED paths and checksums
```

Every allocation calibrates its own Gazebo installation; the tracked Windows
calibration is not reused or overwritten. A failed mission with valid recorded
telemetry is a completed experiment and its videos go to `FAILED`. Pipeline,
model-parity or video failures make the array task fail. Startup failures without
flight telemetry have a `video_unavailable.json` record rather than invented video.

## Monitoring and recovery

### ROS logging fails under `/home1/awagh/.ros/log`

The earlier worker combined `--no-home` with `APPTAINERENV_HOME`. Apptainer
rejects that environment override, leaving ROS to write under the unmounted,
read-only host home path. This is a container startup failure before navigation.

If the same warning/error appears after submitting a new campaign, first verify
which worker was copied. A new timestamp alone does not establish that the
checkout contained the fix. On CARC, inspect the failing campaign's source and
its actual launch arguments (replace the campaign path with your failed run):

```bash
campaign=/scratch1/awagh/ares-gazebo/campaigns/swarm_20261203T083226Z_d592d27c
grep -n -E -- '--no-home|ROS_LOG_DIR|RUNTIME_REVISION' "$campaign/source/gazebo_test_pipeline/carc/run_task.py"
cat "$campaign"/tasks/task_000/calibration_*/invocation.json
```

An old worker has `--no-home` and lacks the explicit `ROS_LOG_DIR` assignment.
The current worker identifies itself as `scratch-home-v1` in Slurm stdout and at
the top of each `console.log`. Each `invocation.json` records its source path,
SHA-256, home and selected runtime directory settings (not the host environment).
If those settings are correct but ROS still uses `/home1/awagh`, preserve both
the invocation record and console output: that points to a subsequent runtime
override rather than an unpatched worker.

Transfer from Windows PowerShell using a relative source path, then verify the
destination checkout before submitting:

```powershell
Set-Location A:\Projects\ARES
Get-FileHash .\gazebo_test_pipeline\carc\run_task.py -Algorithm SHA256
scp .\gazebo_test_pipeline\carc\run_task.py awagh@hpc-transfer1.usc.edu:/scratch1/awagh/ARES/gazebo_test_pipeline/carc/run_task.py
```

```bash
cd /scratch1/awagh/ARES
pwd -P
sha256sum gazebo_test_pipeline/carc/run_task.py
grep -n -E 'RUNTIME_REVISION|ROS_LOG_DIR=str' gazebo_test_pipeline/carc/run_task.py
```

The SHA-256 must match the Windows output (case does not matter). If your CARC
checkout is elsewhere, use that same absolute directory in both the transfer
destination and the commands. A transfer to a different checkout will not fix
the worker copied by the launcher you are running.

The worker now mounts each attempt's scratch `home/` using `--home SRC:DEST`
and explicitly sets `ROS_HOME`, `ROS_LOG_DIR` and the XDG cache/config/state/runtime
directories to writable scratch paths. This applies to calibration, flights and
video rendering. `runtime/` has owner-only permissions. Host MATLAB keeps its
normal home. ROS logs are retained in each attempt's `home/.ros/log/`.

After transferring the updated `carc/run_task.py` into the CARC checkout, submit
**new campaigns** below. No SIF rebuild, model export or MATLAB module change is
needed for this fix. `--resume` uses the old frozen source and will repeat the
failure; do not edit the old snapshot or its checksum manifest.

```bash
cd /scratch1/awagh/ARES
conda activate /scratch1/awagh/conda-envs/ares-map-temporal
export ARES_CARC_PYTHON="$(command -v python)"
export ARES_MATLAB_MODULE=matlab/2025b
export ARES_APPTAINER_MODULE=apptainer/1.5.5
export ARES_GZ_IMAGE=/scratch1/awagh/ares-gazebo/runtime/jazzy-harmonic.sif

bash gazebo_test_pipeline/carc/run_single_uav.sh --scenario S0_baseline --start W1 --seeds 513 --stop-time 5
bash gazebo_test_pipeline/carc/run_swarm.sh --scenario S0_baseline --seeds 513 --stop-time 5
```

Both commands submit new Slurm jobs. The five-second limit checks startup and
integration; goal-completion failure is expected if the mission is truncated.
Once these checks work, omit the scenario/start/seed/time overrides to run each
full campaign. Result videos still go to the `PASSED/` and `FAILED/` scratch
folders documented above.

The warning about `10_nvidia.json` is separate from the ROS logging exception.
The NVIDIA mode already binds the host EGL vendor directory when available,
but successful GPU rendering must still be established by the allocation's
Gazebo diagnostics. If diagnostics subsequently report EGL/renderer errors, try
a separate CPU/software smoke job to isolate the graphics setup:

```bash
bash gazebo_test_pipeline/carc/run_swarm.sh --scenario S0_baseline --seeds 513 --stop-time 5 --partition main --gpus 0 --software-rendering
```

This creates a separately recorded software-rendering campaign; it does not
validate the CARC NVIDIA driver setup.

### Resume an unchanged campaign

```bash
squeue --me
sacct -j JOB_ID --format=JobID,State,ExitCode,Elapsed,MaxRSS

# Use the campaign directory printed by the first submission:
bash gazebo_test_pipeline/carc/run_single_uav.sh --resume /scratch1/awagh/ares-gazebo/campaigns/single_TIMESTAMP_ID
bash gazebo_test_pipeline/carc/run_swarm.sh --resume /scratch1/awagh/ares-gazebo/campaigns/swarm_TIMESTAMP_ID
```

Resume resubmits incomplete/failed array elements with their original resources
and frozen inputs. Completed cases are reused only while result/video checksums
still match. Interrupted rendering is retried from recorded telemetry, avoiding
another flight; available partial-flight footage is archived before retrying an
interrupted experiment. Add `--retry-all` to revisit completed elements after a
manual file loss. Attempt directories and existing footage are retained.

Slurm sends a warning three minutes before wall time. The shell forwards it to
the host driver, which asks the Python runner to save its current trace through
the normal error path, then performs bounded child-process cleanup. A forced
SIGKILL/node loss can still lose the in-memory portion of the current flight;
previous completed runs/videos remain on scratch. These jobs do not retrain or
automatically chain new allocations.

## CI and validation scope

`.github/workflows/matlab-ci.yml` retains the existing Windows MATLAB telemetry
job and adds Linux tests for matrix coverage, checksums, supervision, interruption,
recovery and video routing. A container regression check reproduces the ROS
logging failure with a read-only home and verifies logging to attempt scratch.
It previews both campaigns, checks Bash/ShellCheck,
builds the same ROS runtime, calibrates actual Gazebo under software rendering
and produces four playable MP4s from short **synthetic replay fixtures** spanning
both single/swarm replay types and both score folders. Synthetic videos test rendering and
archiving, not navigation performance. Private weights/MATLAB credentials and
CARC credentials are not required by the new GitHub job.

Native Linux MATLAB licensing/toolboxes, Apptainer site policy, Slurm scheduling
and NVIDIA/EGL on CARC require the initial allocated smoke check above. Local
Docker tests do not establish those site-specific properties.

References: [CARC Apptainer](https://www.carc.usc.edu/user-guides/hpc-systems/software/apptainer),
[CARC jobs](https://www.carc.usc.edu/user-guides/hpc-systems/using-our-hpc-systems/running-jobs),
[Slurm arrays](https://slurm.schedmd.com/job_array.html),
[Apptainer GPU binding](https://apptainer.org/docs/user/latest/gpu.html).
