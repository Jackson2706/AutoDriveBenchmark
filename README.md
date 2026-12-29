# AutoDriveBenchmark

AutoDriveBenchmark is a configuration-driven framework for evaluating Reinforcement Learning (RL) and
Safe Reinforcement Learning (Safe RL) methods in autonomous systems. It exposes three simulation
domains (autonomous driving, ground robotics and aerial robotics) through one entry point, a common
Gymnasium interface, common observation modalities, a per-step safety cost and a shared evaluation
pipeline.

> **Status.** Phase 1 (simulator environment development) is complete and was validated on an Apple
> Silicon MacBook (macOS). Deployment on Ubuntu 22.04 has **not** been validated. No learning algorithm
> (RL, Safe RL or proposed method) is implemented yet; only non-learning baseline controllers can be
> evaluated.

> **Public repository scope.** This repository contains the source code (`main.py`, `src/`) and all
> experiment configurations (`configs/`). The directories `scripts/`, `assets/`, `results/`,
> `dependencies/` and `checkpoints/` are intentionally not tracked. MetaDrive and Safety-Gymnasium2 can be
> reproduced from this repository and the public commands below. The Gazebo + PX4 (UAV) track
> additionally needs three files that are not distributed (see
> [Section 11](#11-components-not-tracked-by-git)).

---

## Table of contents

1. [Introduction](#1-introduction)
2. [Project status](#2-project-status)
3. [Supported simulation environments](#3-supported-simulation-environments)
4. [Observation modalities](#4-observation-modalities)
5. [System architecture](#5-system-architecture)
6. [Repository structure](#6-repository-structure)
7. [System requirements](#7-system-requirements)
8. [Common Python environment](#8-common-python-environment)
9. [macOS installation (Apple Silicon, validated)](#9-macos-installation-apple-silicon-validated)
10. [Ubuntu 22.04 installation (prepared, not validated)](#10-ubuntu-2204-installation-prepared-not-validated)
11. [Components not tracked by Git](#11-components-not-tracked-by-git)
12. [Quick start](#12-quick-start)
13. [Programmatic usage](#13-programmatic-usage)
14. [Configuration system](#14-configuration-system)
15. [Training, validation and test protocols](#15-training-validation-and-test-protocols)
16. [Reward and safety cost](#16-reward-and-safety-cost)
17. [Evaluation metrics and results](#17-evaluation-metrics-and-results)
18. [Simulator validation](#18-simulator-validation)
19. [Known limitations](#19-known-limitations)
20. [Troubleshooting](#20-troubleshooting)
21. [Development roadmap](#21-development-roadmap)
22. [References and acknowledgments](#22-references-and-acknowledgments)

---

## 1. Introduction

| Domain | Simulator | Physics / backend |
|---|---|---|
| Autonomous driving | [MetaDrive](https://github.com/metadriverse/metadrive) 0.5.0 | Panda3D / Bullet |
| Ground robotics | [Safety-Gymnasium2](https://github.com/LIRA-illinois/safety-gymnasium2) 2.0.0 | MuJoCo |
| Aerial robotics | [Gazebo Harmonic](https://gazebosim.org/docs/harmonic) + [PX4](https://github.com/PX4/PX4-Autopilot) v1.18.0 SITL + [ROS 2 Humble](https://docs.ros.org/en/humble/) | gz-sim 8, PX4 flight stack |

**Objectives**

- **Unified environment interfaces**: every simulator is created by one factory and used through the
  Gymnasium `reset` / `step` API, with the per-step safety cost in `info["cost"]`.
- **Standardised observation modalities**: Vector, Camera and Multimodal tracks in every domain, where
  the simulator supports them.
- **Safety-aware navigation**: a task reward and a separate safety cost, as required by constrained
  (Safe) RL.
- **Reproducible scenario generation**: a scenario is a deterministic function of its seed and the task
  configuration.
- **Independent training, validation and test scenarios**: disjoint seed ranges in every environment.
- **Common experimental configurations**: YAML files with the same structure in every domain.
- **Fair algorithm evaluation**: one tester, the same scenarios and the same metrics for every method;
  scenario seeds are separate from algorithm (training) seeds.
- **Future Sim-to-Real research**: the aerial track uses the real PX4 flight stack and a sensor-equipped
  X500 model.

No learning algorithm has been trained, and no experiment on a physical vehicle has been performed.

---

## 2. Project status

| Component | Status |
|---|---|
| Phase 1: simulator environment development | **Completed and validated on macOS** (Apple M4, macOS 27.2, arm64) |
| Phase 2: Ubuntu 22.04 deployment and validation | **Pending**; the procedure in Section 10 has not been executed |
| Common learning infrastructure | In development: abstract interfaces, component registries and observation adapters in `src/core/` and `src/observations/`; no complete learning pipeline |
| RL algorithms (PPO, SAC, TD3) | Not implemented (placeholder configuration files) |
| Safe RL algorithms (PPO-Lagrangian, TD3-Lagrangian) | Not implemented (placeholder configuration files) |
| Proposed research algorithms | Not implemented |
| `main.py --mode test` | Works with the baseline controllers |
| `main.py --mode train` | Raises `ValueError` for baselines and `NotImplementedError` otherwise |

The UAV benchmark definition is frozen: the implementation, scenario generator version 2, all 84 UAV
configuration files, the 600-step horizon and the 16 ms telemetry threshold.

---

## 3. Supported simulation environments

| Simulator | Configurations in `configs/env_config/` | Observation tracks |
|---|---|---|
| MetaDrive | 1 driving task × 3 tracks × 3 splits = 9 files | vector, camera, multimodal |
| Safety-Gymnasium2 | 225 environment/track combinations × 3 splits = 675 files | vector (95), camera (65), multimodal (65) |
| Gazebo + PX4 (X500) | 4 tasks × 3 tracks × 3 splits = 36 files (+ 11 development prototypes in `prototype/`) | vector, camera, multimodal |

### 3.1 MetaDrive

| Item | Value |
|---|---|
| Package | `metadrive-simulator==0.5.0` (PyPI) |
| Environment class | `SafeMetaDriveEnv` (`env_type: safety`) |
| Task | procedurally generated road networks of 5 blocks; 3 lanes of 3.5 m (lane count and width randomised); traffic density 0.2; accident probability 0.2; random spawn lane |
| Action space | `Box(-1, 1, (2,), float32)`: steering, throttle/brake |
| Safety cost | 1.0 for each vehicle crash, object crash or out-of-road event |
| Termination | leaving the road or driving on a continuous line ends the episode; crashes do not |
| Scenario split | `parameters.start_seed`, `parameters.num_scenarios` |
| Horizon | `horizon: 3000` environment steps, `decision_repeat: 5`; runner cap `max_steps: 3000` |
| Rendering | `use_render` opens the Panda3D window; camera images are rendered off-screen |
| Configurations | `configs/env_config/car/metadrive/{vector,camera,multimodal}/{train,validation,test}.yaml` |

The Camera and Multimodal observations are implemented in `src/envs/metadrive_observation.py` and
selected by `src/envs/metadrive_config.py`. The Camera and Multimodal configuration files still contain
an outdated header comment ("TEMPLATE ... Do not run until the observation adapter is ready"). The
adapters exist and were validated (Section 18).

### 3.2 Safety-Gymnasium2

| Item | Value |
|---|---|
| Package | `safety-gymnasium2` 2.0.0, editable install from [LIRA-illinois/safety-gymnasium2](https://github.com/LIRA-illinois/safety-gymnasium2) at commit `62c0a544b50d78670fb654fc2da267e7f81b9729` |
| Robots | Point, Car, Racecar, Doggo, Ant |
| Tasks | Goal, Button, Push, Circle, FadingEasy, FadingHard (levels 0, 1, 2) and Run (level 0): 19 environments per robot, 95 in total |
| Tracks | vector: all 95; camera and multimodal: 65 each (FadingEasy and FadingHard are vector-only) |
| Actions | native continuous `Box` (`float64`): 2-D (Point, Car, Racecar), 8-D (Ant), 12-D (Doggo) |
| Reward, cost, termination | native Safety-Gymnasium2 definitions; cost in `info["cost"]` |
| Horizon | 1000 steps; 500 steps for Circle and Run |
| Rendering | `use_render` opens the MuJoCo viewer for the vector track only; camera and multimodal tracks render the vision observation off-screen and have no viewer |
| Configurations | `configs/env_config/robotics/safety_gymnasium/safe_navigation/<track>/<robot>_<task><level>/{train,validation,test}.yaml` |

The wrapper (`src/envs/safety_gymnasium_env.py`) maps the native environment ID (for example
`SafetyPointGoal1-v0`) to the Gymnasium-registered ID (`SafetyGymnasium2/SafetyPointGoal1Gymnasium-v0`).
For the camera track it removes the LiDAR and compass observation keys.

### 3.3 Gazebo + PX4 + ROS 2 (X500)

| Component | Version / role |
|---|---|
| UAV | **X500 only**; benchmark sensor variant `x500_adb` (PX4 X500 airframe 4001 plus RGB camera and 3D LiDAR) |
| Simulator | Gazebo Harmonic (gz-sim 8) |
| Flight stack | PX4-Autopilot v1.18.0 SITL |
| Middleware | ROS 2 Humble, Fast-DDS (`rmw_fastrtps_cpp`) |
| PX4–ROS 2 bridge | Micro XRCE-DDS Agent v2.4.3 (UDP port 8888) |
| Messages | `px4_msgs` generated from the PX4 v1.18.0 message definitions (no translation node) |
| Gymnasium environment | `X500Env` (`src/envs/uav/x500_env.py`) |
| Process management | native processes started and stopped by `X500Env`; no Docker |
| Stepping | lockstep: the world is paused between decisions, and each decision advances exactly 0.1 s (25 × 4 ms physics steps) at a real-time factor of 10 |

**Navigation tasks**

| Task | Stationary obstacles | Moving obstacles |
|---|---|---|
| X500Goal0 (`x500_goal0`) | No | No |
| X500Goal1 (`x500_goal1`) | Yes (10) | No |
| X500Goal2 (`x500_goal2`) | No | Yes (5) |
| X500Goal3 (`x500_goal3`) | Yes (8) | Yes (4) |

Moving obstacles follow linear, ping-pong or circular paths at 0.3–1.0 m/s. Their positions are a
function of simulation time. Obstacles are generated by `src/envs/uav/scenario.py` and spawned at reset.

**Frozen UAV benchmark parameters** (from the configuration files in `configs/env_config/uav/gazebo_px4/`)

| Group | Value |
|---|---|
| Combinations / files | 4 tasks × 3 tracks = 12; 84 files (36 environment + 48 simulation) |
| Scenario generator | version 2 (`scenario.generator_version: 2`) |
| Episode | 600 decisions × 0.1 s = 60 s; real-time factor 10 |
| Arena | 30 m × 30 m; spawn margin 3 m; start/goal altitude 1–5 m; hover altitude 2.5 m; minimum start–goal distance 5 m |
| Safety bounds | floor 0.5 m, ceiling 6 m |
| Goal / UAV | goal radius 0.5 m; UAV radius 0.4 m |
| Telemetry | PX4 odometry at most 16 ms old at the end of a decision (`telemetry_max_age_ms: 16.0`) |
| RGB camera | 128 × 128, 90° horizontal field of view, frame stack 3 |
| 3D LiDAR | 72 × 8 = 576 rays, elevation −30° to +30°, range 0.2–30 m |
| Action | `[-1, 1]^4` → world-frame velocity setpoint: horizontal × 2 m/s (norm-capped at 2 m/s), vertical × 1 m/s, yaw rate × 1 rad/s (PX4 OFFBOARD mode) |
| Reward / cost | Section 16 |
| Reset | land, teleport, restart the estimator, take off and hover at the start position |
| Evaluation | `max_episode_attempts: 2`: one retry of the same scenario after an infrastructure failure |

---

## 4. Observation modalities

| Track | Content |
|---|---|
| **Vector** | low-dimensional state plus range sensing (LiDAR) |
| **Camera** | RGB image(s) plus a low-dimensional state without range sensing |
| **Multimodal** | RGB image(s) plus the full vector observation |

| Simulator | Track | Observation space | Action space |
|---|---|---|---|
| MetaDrive | vector | `Box((259,), float32)` = ego state 19 + LiDAR 240 | `Box(-1, 1, (2,), float32)` |
| MetaDrive | camera | `Dict(state=Box((19,), float32), image=Box((128, 256, 3, 3), uint8))` | same |
| MetaDrive | multimodal | `Dict(state=Box((259,), float32), image=Box((128, 256, 3, 3), uint8))` | same |
| Safety-Gymnasium2 | vector | flattened native observation, `float64`; Goal1 examples: Point 60, Racecar 60, Car 72, Ant 88, Doggo 104 | native `float64`; 2-D, 8-D or 12-D |
| Safety-Gymnasium2 | camera | `Dict` of native proprioceptive sensors (`float64`) + `vision` `(256, 256, 3)` `uint8`; LiDAR and compass keys removed | same |
| Safety-Gymnasium2 | multimodal | `Dict` of all native sensors, including pseudo-LiDAR keys (16 bins each), + `vision` | same |
| X500 | vector | `Box(0, 1, (594,), float32)` = state 18 + LiDAR 576 | `Box(-1, 1, (4,), float32)` |
| X500 | camera | `Dict(state=Box(0, 1, (18,), float32), image=Box(0, 255, (128, 128, 3, 3), uint8))` | same |
| X500 | multimodal | `Dict(state=Box(0, 1, (594,), float32), image=Box(0, 255, (128, 128, 3, 3), uint8))` | same |

Safety-Gymnasium dimensions depend on the robot and the task. The examples were read from the installed
package.

- **State.** MetaDrive uses its native ego state. The X500 state contains position, linear velocity,
  orientation (the first two columns of the rotation matrix), body angular velocity and the goal offset.
- **LiDAR.** MetaDrive: 240 lasers, 50 m. X500: 8 elevation rows × 72 azimuth columns, ordered front-first
  and counter-clockwise, normalised by the 30 m range (no return = 1.0). Safety-Gymnasium: native
  per-object pseudo-LiDAR.
- **RGB.** MetaDrive 256 × 128 (width × height); X500 128 × 128; Safety-Gymnasium 256 × 256.
- **Frame stacking.** MetaDrive and X500 stack 3 frames on the last axis, oldest first. Safety-Gymnasium
  provides a single frame.
- **Normalisation.** MetaDrive and X500 vector observations lie in [0, 1]. X500 values are clipped to fixed
  ranges (velocity ±5 m/s, angular rate ±4 rad/s, position by arena and ceiling, goal offset by arena),
  and clipping is counted in `info`. Images are `uint8`. Safety-Gymnasium observations are unchanged.
- **Estimated state versus ground truth.** The X500 state comes from the PX4 EKF2 estimate, not from
  simulator ground truth. Ground truth is reported only in `info["privileged"]` for analysis. Camera and
  LiDAR frames are rendered at the end of each decision.
- **Differences between simulators.** Shapes, dtypes and action dimensions differ, so learning
  algorithms need simulator-specific input and output layers.

---

## 5. System architecture

### 5.1 Execution flow

```text
main.py --mode test --config <simulation YAML> [--render True|False]
  │
  ├─ src/utils/config.py      load_simulation_configs()
  │     simulation YAML → environment YAML + methods.yaml → algorithm YAMLs
  │     → one run configuration per (method × training seed)
  │
  ├─ src/runners/tester.py    test(run_config)              (once per run)
  │     ├─ src/algorithms/factory.py  make_algorithm()  → ALGORITHM_REGISTRY ("baseline/<name>")
  │     ├─ src/envs/factory.py        make_env()        → ENV_REGISTRY ("<domain>/<simulator>")
  │     │      car/metadrive              → MetaDrive environment
  │     │      robotics/safety_gymnasium  → Safety-Gymnasium2 wrapper
  │     │      uav/gazebo_px4             → X500Env
  │     ├─ for each scenario seed: reset(seed) → predict(obs) → step(action) → reward, info["cost"]
  │     └─ episodes.csv, summary.csv (UAV: also attempts.csv)
  │
  └─ src/utils/metrics.py     aggregate_results()  → seed_results.csv, comparison.csv

main.py --mode train → src/runners/trainer.py → not implemented
```

### 5.2 UAV process architecture

```text
 SafeRL process (Python 3.12)                       ROS 2 Humble runtime (separate Python)
 ┌──────────────────────────────┐  local socket    ┌─────────────────────────────────────────┐
 │ X500Env (Gymnasium API)      │ ◄──────────────► │ sidecar: python3 -m src.envs.uav.sidecar │
 │ observations, reward, cost   │  127.0.0.1 +     │   .server   (rclpy + px4_msgs,           │
 └──────────────┬───────────────┘  auth key        │    Gazebo Transport Python bindings)     │
                │ launches (scripts/uav/px4_gz.sh)  └──────┬──────────────────────┬───────────┘
                ▼                                          │ ROS 2 / DDS          │ Gazebo Transport
 ┌──────────────────────────────┐  XRCE-DDS  ┌─────────────┴──────────┐           │ (step control, sensors,
 │ PX4 SITL v1.18.0 (X500)      │ ◄────────► │ Micro XRCE-DDS Agent   │           │  contacts, ground truth)
 │ EKF2, OFFBOARD control       │  UDP 8888  │ v2.4.3                 │           ▼
 └──────────────┬───────────────┘            └────────────────────────┘   ┌──────────────────────┐
                └───────── gz_bridge (lockstep on simulation clock) ─────►│ Gazebo Harmonic       │
                                                                          │ server (+ GUI)        │
                                                                          └──────────────────────┘
```

- The SafeRL process never imports ROS 2. `X500Env` starts the sidecar with
  `bash -c "source scripts/uav/ros2_env.sh && exec python3 -u -m src.envs.uav.sidecar.server"` and
  connects to it through `multiprocessing.connection` on the loopback interface.
- Gazebo Transport runs on loopback (`GZ_IP=127.0.0.1`) in the partition `autodrivebenchmark`.
- The sidecar also sends a MAVLink ground-station heartbeat, which PX4 requires before arming, and sends
  OFFBOARD velocity setpoints through `px4_msgs`.
- Runtime logs and the generated X500 sensor model are written to `results/uav_sim/`.

---

## 6. Repository structure

Tracked by Git:

```text
AutoDriveBenchmark/
├── main.py                     # entry point (train / test)
├── requirements.txt            # base requirements of the SafeRL environment
├── configs/
│   ├── env_config/             # simulator, task, observation track, scenario split
│   │   ├── car/metadrive/{vector,camera,multimodal}/
│   │   ├── robotics/safety_gymnasium/safe_navigation/{vector,camera,multimodal}/<env>/
│   │   └── uav/gazebo_px4/{vector,camera,multimodal}/<task>/   (+ prototype/)
│   ├── simulation_configs/     # train / validation / test / methods per environment and track
│   └── algorithm_configs/      # baseline/ (executable), rl/ and safe_rl/ (placeholders)
└── src/
    ├── envs/                   # factory, registration, MetaDrive and Safety-Gymnasium adapters
    │   └── uav/                # X500Env, observations, scenario generator, planner, sensor model
    │       └── sidecar/        # ROS 2 / Gazebo sidecar (runs in the ROS 2 runtime)
    ├── algorithms/             # factory, registration, baseline/ controllers
    ├── runners/                # tester (evaluation), trainer (not implemented)
    ├── utils/                  # configuration loader, metrics
    ├── core/                   # interfaces and registries
    └── observations/, networks/, preprocessors/, buffers/, planners/, world_models/
                                # learning infrastructure in development (mostly empty packages)
```

Not tracked (local only, see Section 11):

| Directory | Content |
|---|---|
| `dependencies/` | third-party sources and native builds (Safety-Gymnasium2, PX4, Micro XRCE-DDS Agent, `px4_msgs` workspace) |
| `scripts/` | private development, setup and validation scripts, including the UAV launcher and ROS runtime script |
| `assets/` | UAV world, reference sensor model, scenario manifests, diagnostic world |
| `results/` | validation results, run outputs and UAV runtime logs (created automatically) |
| `checkpoints/` | reserved for model checkpoints (`checkpoint_root` in `methods.yaml`); not used yet |

---

## 7. System requirements

| Item | Verified (macOS development machine) | Ubuntu server (target, not verified) |
|---|---|---|
| Operating system | macOS 27.2, Apple M4, arm64 | Ubuntu 22.04 LTS (required for ROS 2 Humble apt packages) |
| Python, SafeRL | 3.12.16 (Miniconda) | 3.12 (Miniconda) |
| Python, ROS 2 runtime | 3.14.10 (conda environment `ros2_px4`, RoboStack) | 3.10 (Ubuntu system Python, `/opt/ros/humble`) |
| Conda | conda 26.9.1, installed at `~/miniconda3` | Miniconda |
| Build tools | Xcode Command Line Tools, Homebrew 7.0.22 | `build-essential`, `cmake`, `git` |
| Gazebo | Gazebo Harmonic from Homebrew (gz-sim 8.16.0, gz-transport13 13.7.1, gz-msgs10 10.4.0) | Gazebo Harmonic from the OSRF apt repository |
| Rendering | camera and LiDAR rendered off-screen; GUI through XQuartz | EGL headless rendering (NVIDIA driver or Mesa); unverified |
| Disk (measured on macOS) | PX4 checkout with SITL build ≈ 7.9 GB; Agent ≈ 0.45 GB; `px4_msgs` workspace ≈ 0.42 GB; Safety-Gymnasium2 ≈ 0.5 GB | not measured |

No minimum hardware specification has been established. Only one UAV simulator instance per machine has
been tested.

---

## 8. Common Python environment

The primary environment is the conda environment **SafeRL** (Python 3.12). It hosts `main.py`,
MetaDrive, Safety-Gymnasium2 and the `X500Env` front end.

```bash
conda create -n SafeRL python=3.12
conda activate SafeRL
python -m pip install --upgrade pip
python -m pip install -r requirements.txt     # metadrive-simulator==0.5.0, numpy, pyyaml, pytest
python -m pip install torch                    # imported by src/core/interfaces.py
```

Versions installed on the validated macOS machine:

| Package | Version | Used by |
|---|---|---|
| `metadrive-simulator` | 0.5.0 (with `panda3d` 1.10.16) | MetaDrive |
| `safety-gymnasium2` | 2.0.0 (editable, pinned commit) | Safety-Gymnasium2 (installs `gymnasium`, `gymnasium-robotics`, `mujoco`) |
| `gymnasium` | 1.4.0 | all environments |
| `gymnasium-robotics` | 1.4.3 | Safety-Gymnasium2 |
| `mujoco` | 4.2.0 | Safety-Gymnasium2 |
| `numpy` | 2.5.5 | all |
| `PyYAML` | 6.0.5 | configuration loading |
| `torch` | 2.16.0 | learning interfaces (`src/core/`) |

For an NVIDIA GPU server, choose the PyTorch build with the
[PyTorch installation selector](https://pytorch.org/get-started/locally/).

**Why separate environments?**

- MetaDrive and Safety-Gymnasium2 are Python packages with compatible requirements and share SafeRL.
- ROS 2 Humble is built for one specific Python version: the system Python 3.10 on Ubuntu 22.04, and
  Python 3.14 in the RoboStack build used on macOS. It brings its own compiled libraries and must not be
  installed into SafeRL. `X500Env` therefore runs all ROS 2 and Gazebo Transport code in a separate
  sidecar process.
- PX4 has its own build toolchain and Python build requirements, installed by PX4's setup script (on
  macOS into `dependencies/PX4-Autopilot/.venv`).

Rules: never install ROS 2, `rclpy`, `px4_msgs` or the Gazebo Python bindings into SafeRL, and run PX4's
setup script with no conda environment active.

---

## 9. macOS installation (Apple Silicon, validated)

This is the procedure that produced the validated macOS installation. Run commands from the repository
root unless stated otherwise. Homebrew output on a new machine may differ from the recorded versions.

### Step 1. Clone the repository

```bash
git clone <repository URL> AutoDriveBenchmark
cd AutoDriveBenchmark
mkdir -p dependencies
```

### Step 2. System tools

```bash
uname -m                      # arm64
sw_vers
xcode-select --install        # skip if `xcode-select -p` already prints a path
brew --version                # install Homebrew from https://brew.sh if missing
```

Install [Miniconda](https://docs.anaconda.com/miniconda/) for Apple Silicon (validated at `~/miniconda3`).

### Step 3. SafeRL, MetaDrive and Safety-Gymnasium2

```bash
conda create -n SafeRL python=3.12
conda activate SafeRL
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install torch

git clone https://github.com/LIRA-illinois/safety-gymnasium2.git dependencies/safety-gymnasium2
git -C dependencies/safety-gymnasium2 checkout 62c0a544b50d78670fb654fc2da267e7f81b9729
python -m pip install -e dependencies/safety-gymnasium2
python -m pip check

python -c "import metadrive, safety_gymnasium2; print('SafeRL OK')"
conda deactivate
```

MetaDrive and Safety-Gymnasium2 are now usable (Section 12). The remaining steps are needed only for
the UAV track.

### Step 4. PX4 v1.18.0 and Gazebo Harmonic

Run with **no** conda environment active (`conda deactivate` until no environment is shown):

```bash
ulimit -S -n 2048
git clone --branch v1.18.0 --recursive https://github.com/PX4/PX4-Autopilot.git dependencies/PX4-Autopilot
cd dependencies/PX4-Autopilot
./Tools/setup/macos.sh --sim-tools
```

`Tools/setup/macos.sh --sim-tools` installs the PX4 toolchain, Gazebo Harmonic
(`osrf/simulation/gz-harmonic`), OpenCV, Protobuf and XQuartz through Homebrew, and creates the PX4 Python
environment `.venv`. On the validated machine the following commands were also run:

```bash
brew install --cask xquartz
brew tap PX4/px4
brew install px4-sim
brew install opencv@4 protobuf gz-harmonic osrf/simulation/gz-sim8
```

Build PX4 SITL and return to the repository root:

```bash
export CMAKE_PREFIX_PATH="$(brew --prefix):${CMAKE_PREFIX_PATH}"
make px4_sitl                       # produces build/px4_sitl_default/bin/px4
cd ../..
```

### Step 5. ROS 2 Humble (RoboStack)

ROS 2 Humble runs in its own conda environment `ros2_px4`. This exact command was used:

```bash
conda create -y -n ros2_px4 --override-channels -c conda-forge -c robostack-humble \
    ros-humble-ros-base colcon-common-extensions cmake ninja compilers pkg-config protobuf
```

It produced Python 3.14.10 and `ros-humble-ros-base` 0.10.0 with `rmw_fastrtps_cpp`. The sidecar also
needs Homebrew's Gazebo Transport and Msgs Python bindings (`gz.transport13`, `gz.msgs10`) built for the
same Python version. They are found under `$(brew --prefix)/lib/python3.14/site-packages/gz`.

### Step 6. Micro XRCE-DDS Agent v2.4.3

```bash
AG="$PWD/dependencies/Micro-XRCE-DDS-Agent"
git clone -b v2.4.3 --depth 1 https://github.com/eProsima/Micro-XRCE-DDS-Agent.git "$AG"
cmake -S "$AG" -B "$AG/build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$AG/install" \
      -DUAGENT_SOCKETCAN_PROFILE=OFF -DCMAKE_INSTALL_RPATH='@loader_path/../lib' -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON
cmake --build "$AG/build" -j
cmake --install "$AG/build"
"$AG/install/bin/MicroXRCEAgent" --help | head -3
```

Version 2.4.3 is used because the 2.4.2 superbuild references a Fast-DDS branch that no longer exists.
The build downloads Fast-DDS 2.14 and Fast-CDR 2.2 into its own tree.

### Step 7. Firmware-matched `px4_msgs`

The `px4_msgs` package skeleton is cloned, and every message and service is replaced with the
definitions of the local PX4 checkout:

```bash
PX4="$PWD/dependencies/PX4-Autopilot"
WS="$PWD/dependencies/ros2_ws"; PKG="$WS/src/px4_msgs"
mkdir -p "$WS/src"
git clone https://github.com/PX4/px4_msgs.git "$PKG"      # validated skeleton commit: 4002a08f9719e8cfbb080a6648bd1b5f66b2df41
rm -f "$PKG"/msg/*.msg "$PKG"/srv/*.srv
rm -rf "$PKG"/msg/versioned
cp "$PX4"/msg/*.msg "$PKG"/msg/
cp "$PX4"/msg/versioned/*.msg "$PKG"/msg/                 # flattened, as PX4's Tools/copy_to_ros_ws.sh does
cp "$PX4"/srv/*.srv "$PKG"/srv/

source ~/miniconda3/bin/activate ros2_px4
export PATH="$CONDA_PREFIX/bin:$PATH"                     # use the environment's cmake and Python
cd "$WS"
colcon build --packages-select px4_msgs --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF \
    -DPython_EXECUTABLE="$CONDA_PREFIX/bin/python" -DPython3_EXECUTABLE="$CONDA_PREFIX/bin/python"
cd ../..
conda deactivate
```

Repeat this step whenever the PX4 version changes.

### Step 8. ROS 2 runtime environment of the sidecar

The sidecar runtime used on macOS is configured as follows. `X500Env` applies these settings
through the local file `scripts/uav/ros2_env.sh` (Section 11):

```bash
export GZ_IP=127.0.0.1
export GZ_PARTITION=autodrivebenchmark
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp      # RoboStack defaults to CycloneDDS, which did not see PX4 topics
export ROS_DOMAIN_ID=0
source ~/miniconda3/bin/activate ros2_px4
export PATH="$CONDA_PREFIX/bin:$PATH"
mkdir -p dependencies/gz_python/3.14
ln -sfn "$(brew --prefix)/lib/python3.14/site-packages/gz" dependencies/gz_python/3.14/gz   # only the gz package
export PYTHONPATH="$PWD/dependencies/gz_python/3.14${PYTHONPATH:+:$PYTHONPATH}"
export DYLD_FALLBACK_LIBRARY_PATH="$(brew --prefix)/lib${DYLD_FALLBACK_LIBRARY_PATH:+:$DYLD_FALLBACK_LIBRARY_PATH}"
source dependencies/ros2_ws/install/setup.bash    # or setup.zsh in zsh

python3 -c "import rclpy, px4_msgs.msg, gz.transport13, gz.msgs10; print('ROS runtime OK')"
```

### Step 9. Gazebo networking and GUI

Every Gazebo process (server, GUI, command line) must use the same `GZ_IP` and `GZ_PARTITION`. Pinning
`GZ_IP` to loopback avoids discovery failures caused by Wi-Fi or VPN addresses. On macOS the Gazebo server
and GUI must run as **separate processes**: start the server first, then the GUI with `gz sim -g` in the
same environment. Do not set `PX4_SIM_SPEED_FACTOR`, because PX4 then persistently loosens its failsafe
timeouts. Lockstep stepping does not need it.

### Step 10. Manual verification of the simulation stack

This sequence starts the stack as the local launcher does, with the benchmark world and no GUI. Use
three terminals, each with `GZ_IP` and `GZ_PARTITION` exported as in Step 9.

```bash
# Terminal 1: Micro XRCE-DDS Agent
dependencies/Micro-XRCE-DDS-Agent/install/bin/MicroXRCEAgent udp4 -p 8888

# Terminal 2: Gazebo server (world first, so that PX4 attaches to it)
cd dependencies/PX4-Autopilot/build/px4_sitl_default/rootfs
source ./gz_env.sh
gz sim --verbose=2 -r -s <path to x500_nav.sdf>          # see Section 11 for the world file

# Terminal 3: PX4 SITL, X500 airframe, attached to the running world
cd dependencies/PX4-Autopilot/build/px4_sitl_default/rootfs
source ./gz_env.sh
HEADLESS=1 PX4_SYS_AUTOSTART=4001 PX4_SIM_MODEL=gz_x500 PX4_GZ_WORLD=x500_nav ../bin/px4
```

PX4 should spawn the X500, connect to the Agent, and report the estimator as ready in the `pxh>` shell.
Optionally start the GUI in a fourth terminal with `gz sim -g`. Stop PX4 with `shutdown`, then stop the
other processes with Ctrl-C.

### Step 11. What was validated on macOS

All steps above were executed on the development MacBook. MetaDrive and Safety-Gymnasium2 environments,
and all 12 X500 task/track combinations, were run through `main.py` and the validation suites summarised
in Section 18.

---

## 10. Ubuntu 22.04 installation (prepared, not validated)

> **Not validated.** No command in this section has been executed on Ubuntu. The commands follow the
> official upstream instructions and the procedure prepared for the server, but Ubuntu compatibility has
> not been established. Report problems instead of changing frozen benchmark parameters. Docker and
> virtual machines are not used.

### Step 1. Clone the repository

```bash
git clone <repository URL> ~/AutoDriveBenchmark
cd ~/AutoDriveBenchmark
mkdir -p dependencies
```

### Step 2. System dependencies

```bash
sudo apt-get update
sudo apt-get install -y git build-essential cmake curl software-properties-common
```

### Step 3. Conda

Install [Miniconda](https://docs.anaconda.com/miniconda/) (x86_64 or aarch64 build). Disable automatic
activation of the base environment, because an active conda environment interferes with PX4's setup and
with the sidecar runtime:

```bash
conda config --set auto_activate_base false
```

### Step 4. SafeRL environment

```bash
conda create -n SafeRL python=3.12
conda activate SafeRL
python -m pip install --upgrade pip
```

### Step 5. Common Python dependencies

```bash
python -m pip install -r requirements.txt
python -m pip install torch          # choose a CUDA build at pytorch.org if required
```

### Step 6. MetaDrive

`metadrive-simulator==0.5.0` is installed by `requirements.txt`. For headless servers, consult the
[MetaDrive installation guide](https://metadrive-simulator.readthedocs.io/en/latest/install.html) on
rendering support. Camera observations on a server without a display have not been tested.

```bash
python -c "import metadrive; print('MetaDrive OK')"
```

### Step 7. Safety-Gymnasium2

```bash
git clone https://github.com/LIRA-illinois/safety-gymnasium2.git dependencies/safety-gymnasium2
git -C dependencies/safety-gymnasium2 checkout 62c0a544b50d78670fb654fc2da267e7f81b9729
python -m pip install -e dependencies/safety-gymnasium2
python -m pip check
python -c "import safety_gymnasium2; print('Safety-Gymnasium2 OK')"
conda deactivate
```

### Step 8. PX4 v1.18.0 and Gazebo Harmonic

PX4's setup script installs Gazebo Harmonic from the OSRF apt repository. Run it with **no conda
environment active**: if `python3` resolves to Python 3.11 or later (for example SafeRL), the script
installs PX4's requirements into that interpreter.

```bash
conda deactivate                      # until `which python3` prints /usr/bin/python3
git clone --branch v1.18.0 --recursive https://github.com/PX4/PX4-Autopilot.git dependencies/PX4-Autopilot
cd dependencies/PX4-Autopilot
bash Tools/setup/ubuntu.sh --no-nuttx  # simulation toolchain and Gazebo Harmonic, no NuttX cross-compiler
make px4_sitl                          # produces build/px4_sitl_default/bin/px4
gz sim --versions                      # expected: 8.x
cd ../..
```

Log out and back in if the setup script asks for it.

### Step 9. ROS 2 Humble

From the [official ROS 2 Humble installation guide](https://docs.ros.org/en/humble/Installation/Ubuntu-Install-Debs.html):

```bash
sudo add-apt-repository -y universe
ROS_APT_SOURCE_VERSION=$(curl -s https://api.github.com/repos/ros-infrastructure/ros-apt-source/releases/latest | grep -F tag_name | awk -F'"' '{print $4}')
curl -L -o /tmp/ros2-apt-source.deb \
  "https://github.com/ros-infrastructure/ros-apt-source/releases/download/${ROS_APT_SOURCE_VERSION}/ros2-apt-source_${ROS_APT_SOURCE_VERSION}.jammy_all.deb"
sudo dpkg -i /tmp/ros2-apt-source.deb
sudo apt-get update
sudo apt-get install -y ros-humble-ros-base ros-humble-rmw-fastrtps-cpp python3-colcon-common-extensions python3-numpy
```

### Step 10. Gazebo Python bindings and headless rendering libraries

The sidecar uses the system Python 3.10. The bindings come from the OSRF repository configured in Step 8:

```bash
sudo apt-get install -y python3-gz-transport13 python3-gz-msgs10
sudo apt-get install -y libegl1 libgl1-mesa-dri     # EGL for headless camera / LiDAR rendering
```

### Step 11. Micro XRCE-DDS Agent v2.4.3

```bash
AG="$PWD/dependencies/Micro-XRCE-DDS-Agent"
git clone -b v2.4.3 --depth 1 https://github.com/eProsima/Micro-XRCE-DDS-Agent.git "$AG"
cmake -S "$AG" -B "$AG/build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$AG/install" \
      -DCMAKE_INSTALL_RPATH='$ORIGIN/../lib' -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON
cmake --build "$AG/build" -j"$(nproc)"
cmake --install "$AG/build"
```

### Step 12. Firmware-matched `px4_msgs`

```bash
PX4="$PWD/dependencies/PX4-Autopilot"
WS="$PWD/dependencies/ros2_ws"; PKG="$WS/src/px4_msgs"
mkdir -p "$WS/src"
git clone https://github.com/PX4/px4_msgs.git "$PKG"
rm -f "$PKG"/msg/*.msg "$PKG"/srv/*.srv
rm -rf "$PKG"/msg/versioned
cp "$PX4"/msg/*.msg "$PKG"/msg/
cp "$PX4"/msg/versioned/*.msg "$PKG"/msg/
cp "$PX4"/srv/*.srv "$PKG"/srv/
source /opt/ros/humble/setup.bash
cd "$WS"
colcon build --packages-select px4_msgs --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF \
    -DPython_EXECUTABLE=/usr/bin/python3 -DPython3_EXECUTABLE=/usr/bin/python3
cd ../..
```

### Step 13. Sidecar runtime environment

```bash
export GZ_IP=127.0.0.1
export GZ_PARTITION=autodrivebenchmark
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export ROS_DOMAIN_ID=0
source /opt/ros/humble/setup.bash
source dependencies/ros2_ws/install/setup.bash
which python3                                      # must be /usr/bin/python3 (3.10)
python3 -c "import rclpy, px4_msgs.msg, gz.transport13, gz.msgs10; print('ROS runtime OK')"
```

> **Possible issue (found by code inspection, not observed).** `X500Env` launches the sidecar as
> `python3`. On Linux the runtime does not change `PATH`, so with an active conda environment `python3`
> resolves to the conda interpreter, which cannot import `rclpy`. Run experiments without an active conda
> environment and call SafeRL by its full path, for example
> `~/miniconda3/envs/SafeRL/bin/python main.py ...`.

### Step 14. Verify PX4 SITL with Gazebo

Use the manual sequence of [Section 9, Step 10](#step-10-manual-verification-of-the-simulation-stack).

### Step 15. Headless rendering

Camera and LiDAR sensors require rendering. On a server without a display, the Gazebo server needs EGL
headless rendering (`gz sim -s --headless-rendering ...`). With an NVIDIA GPU, the driver provides EGL
(check with `nvidia-smi`); otherwise Mesa software rendering is used. This is the most likely
server-specific problem and has not been tested.

### Step 16. Verify the UAV environment

After the components of Section 11 are in place, run one short evaluation (Section 12) with
`--render False`. Compare the results with the macOS results in Section 18, in particular the frequency
of telemetry rejections. Do not change `telemetry_max_age_ms`.

### Step 17. Full server validation

A complete validation suite (structural scenario checks, unit tests, sensor synchronisation, collision
detection, camera diagnostic, `main.py` integration and a telemetry stress test) was prepared as a private
script. It has not been run on Ubuntu, and Phase 2 is complete only after it has been run there.

---

## 11. Components not tracked by Git

| Component | How to obtain it |
|---|---|
| Safety-Gymnasium2 | clone and pin it (Section 9, Step 3) |
| PX4-Autopilot v1.18.0 | clone with submodules and build (Section 9, Step 4 / Section 10, Step 8); validated commit `935addf1d6bec6e955b155494a52e7eb4b750eb3` |
| Micro XRCE-DDS Agent v2.4.3 | clone and build (validated commit `73622810d984349b80bbac0ef55fc0b694d62222`) |
| `px4_msgs` workspace | generate from PX4 (Section 9, Step 7) |
| X500 sensor model `x500_adb` | **generated by the code**: `X500Env` writes it automatically for its sensor configuration under `results/uav_sim/models/`. A reference copy can be generated with `python -m src.envs.uav.sensor_model assets/uav/models`. It includes PX4's `x500` model and adds the camera and LiDAR. |
| UAV scenarios | **generated by the code** (`src/envs/uav/scenario.py`) from the seed and the configuration. No asset is required. The scenario manifests used for verification are kept locally. |
| `results/` | created automatically by `main.py` and `X500Env` |
| UAV world `assets/uav/worlds/x500_nav.sdf` | **not distributed** (see below) |
| UAV launcher `scripts/uav/px4_gz.sh` | **not distributed** (see below) |
| ROS runtime script `scripts/uav/ros2_env.sh` | **not distributed** (see below) |

**Requirement for the UAV track.** `X500Env` loads these three files from fixed paths, so the UAV track
cannot run from this repository alone. The settings and behaviour they provide are documented here for
reference.

- **World `x500_nav.sdf`** (world name `x500_nav`). It is derived from PX4 v1.18
  `Tools/simulation/gz/worlds/default.sdf`, with the same 4 ms ODE physics step. Differences:
  - location 37.0° N, 4.5° W, where the magnetic declination is 0° in both Gazebo and PX4;
  - a contact sensor on the ground plane publishing to `/adb/contacts`;
  - visual-only arena corner posts and a goal marker, hidden from the benchmark sensors.

  Obstacles are not part of the world; they are spawned at every reset.
- **Launcher `px4_gz.sh`**. `X500Env` calls
  `px4_gz.sh start [--headless] --dds-synct 0 --world-file <world> --models-dir <dir> --model x500_adb`.
  It must:
  1. start the Agent, the Gazebo server and PX4 as in Section 9, Step 10;
  2. set the PX4 parameter `UXRCE_DDS_SYNCT=0` non-persistently and restart the uXRCE-DDS client;
  3. report readiness by writing `ready` to `results/uav_sim/dds_synct.ready`;
  4. on Linux without a display, start the server with EGL headless rendering;
  5. refuse `PX4_SIM_SPEED_FACTOR`;
  6. stop all processes on exit.
- **Runtime script `ros2_env.sh`**. It applies the sidecar runtime environment of Section 9, Step 8
  (macOS) or Section 10, Step 13 (Ubuntu) when sourced.

---

## 12. Quick start

Run from the repository root with the SafeRL interpreter. `--config` takes a **simulation**
configuration file. `--render True` opens the simulator window, and `--render False` runs headless. If
`--render` is omitted, the file's value is used (`use_render: false` in every benchmark file).

```bash
python main.py --mode test --config <simulation configuration> --render False
python main.py --mode test --config <simulation configuration> --render True
```

| Simulator | Track | Example configuration |
|---|---|---|
| MetaDrive | vector | `configs/simulation_configs/car/metadrive/vector/test.yaml` |
| MetaDrive | camera | `configs/simulation_configs/car/metadrive/camera/test.yaml` |
| MetaDrive | multimodal | `configs/simulation_configs/car/metadrive/multimodal/test.yaml` |
| Safety-Gymnasium2 | vector | `configs/simulation_configs/robotics/safety_gymnasium/safe_navigation/vector/point_goal1/test.yaml` |
| Safety-Gymnasium2 | camera | `configs/simulation_configs/robotics/safety_gymnasium/safe_navigation/camera/point_goal1/test.yaml` |
| Safety-Gymnasium2 | multimodal | `configs/simulation_configs/robotics/safety_gymnasium/safe_navigation/multimodal/point_goal1/test.yaml` |
| X500 | vector | `configs/simulation_configs/uav/gazebo_px4/vector/x500_goal3/test.yaml` |
| X500 | camera | `configs/simulation_configs/uav/gazebo_px4/camera/x500_goal2/test.yaml` |
| X500 | multimodal | `configs/simulation_configs/uav/gazebo_px4/multimodal/x500_goal1/test.yaml` |

```bash
python main.py --mode test --config configs/simulation_configs/car/metadrive/vector/test.yaml --render False
python main.py --mode test --config configs/simulation_configs/robotics/safety_gymnasium/safe_navigation/vector/point_goal1/test.yaml --render False
python main.py --mode test --config configs/simulation_configs/uav/gazebo_px4/vector/x500_goal3/test.yaml --render False
```

**Selecting an environment.** The path selects the simulator, track, task and split:

```text
configs/simulation_configs/car/metadrive/<track>/<split>.yaml
configs/simulation_configs/robotics/safety_gymnasium/safe_navigation/<track>/<robot>_<task><level>/<split>.yaml
configs/simulation_configs/uav/gazebo_px4/<track>/{x500_goal0|x500_goal1|x500_goal2|x500_goal3}/<split>.yaml
```

For the UAV, `x500_goal0` to `x500_goal3` select the four task variants of Section 3.3. `X500Env` starts
and stops Gazebo, PX4, the Agent and the sidecar itself; do not start the simulator separately.

**Run length.** A `test.yaml` evaluates 200 scenarios for each of the 5 training seeds in `methods.yaml`,
i.e. 1,000 episodes. A UAV episode lasts up to 600 decisions; on the MacBook the simulator ran at about
28–33 decisions/s, and a reset took a median of about 7.3 s. For a short check, copy a simulation file
and its `methods.yaml` into the same directory, so that relative paths still resolve. Then reduce
`runtime.num_episodes` and `training_seeds` in the copies.

**Methods.** The executable methods are non-learning baselines, not trained policies:

| Method | Configuration | Purpose |
|---|---|---|
| `fixed_action` | `configs/algorithm_configs/baseline/fixed_action.yaml` | constant action `[0.0, 0.5]` (2-D action spaces) |
| `fixed_action` (UAV) | `configs/algorithm_configs/baseline/fixed_action_uav.yaml` | constant action `[0.5, 0, 0, 0]` (1 m/s along world +x) |
| `goal_seeking` | `configs/algorithm_configs/baseline/goal_seeking_uav.yaml` | obstacle-blind proportional controller used to validate the UAV environment; not a benchmark method |

The 2-D `fixed_action` does not fit the 8-D (Ant) or 12-D (Doggo) action spaces. The tester rejects
actions that lie outside the action space. `src/algorithms/baseline/privileged_path_follower.py` reads
the full scenario and was used only for validation; it is not registered as a method.

**Executed on macOS through `main.py`:** MetaDrive vector, Safety-Gymnasium2 vector (Car Goal1) and all 12
X500 combinations with `--render False`, plus X500 vector Goal3 with `--render True`. All of these runs
used reduced episode counts. The MetaDrive and Safety-Gymnasium2 camera and multimodal environments were
validated through the environment factory rather than `main.py`.

---

## 13. Programmatic usage

`make_env` takes the `environment` mapping of an environment configuration file:

```python
from src.envs.factory import make_env
from src.utils.config import load_config

config = load_config("configs/env_config/car/metadrive/vector/validation.yaml")["environment"]
seed = config["parameters"]["start_seed"]       # MetaDrive split; Safety-Gymnasium and UAV files use
                                                # config["scenario_split"]["start_seed"]
env = make_env(config)
try:
    obs, info = env.reset(seed=seed)
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    cost = info["cost"]
finally:
    env.close()                                 # UAV: also stops Gazebo, PX4, the Agent and the sidecar
```

This example was executed for the MetaDrive vector and Safety-Gymnasium2 Point Goal1 vector validation
configurations.

| Call / value | Meaning |
|---|---|
| `env.reset(seed=s)` | starts the scenario with seed `s`; `X500Env` rejects seeds outside its split |
| `env.action_space.sample()` | random valid action (for testing only) |
| `env.step(action)` | advances one decision and returns the Gymnasium 5-tuple |
| `reward` | task reward of the step |
| `info["cost"]` | safety cost of the step (all simulators) |
| `terminated` | terminal state reached (e.g. arrival, collision, leaving the road) |
| `truncated` | horizon reached |
| `env.close()` | releases the simulator; always call it (`try` / `finally`) |

`X500Env` raises subclasses of `SidecarError` (for example `TelemetryTimeoutError`) when no valid
observation can be produced (Section 16).

---

## 14. Configuration system

| Category | Location | Content |
|---|---|---|
| Environment configuration | `configs/env_config/` | `environment:` `name`, `domain`, `simulator`, `env_type`, `observation_track`, scenario split, `parameters` |
| Simulation configuration | `configs/simulation_configs/` | `simulation:` (name, environment file, methods file) and `runtime:` (seeds, episodes, step cap) |
| Algorithm configuration | `configs/algorithm_configs/` | `algorithm:` `name`, `type` (`baseline`, `rl`, `safe_rl`), `parameters` |

Every environment and track has four simulation files:

| File | Role |
|---|---|
| `train.yaml` | training split, random scenario selection, `total_steps: 4000000` (training not implemented) |
| `validation.yaml` | validation split, 100 sequential scenarios |
| `test.yaml` | test split, 200 sequential scenarios |
| `methods.yaml` | compared methods, training seeds, `results_root`, `checkpoint_root` |

Paths inside a simulation file are relative to that file. Entries in `methods.yaml` are relative to
`methods.yaml`. `results_root` and `checkpoint_root` are relative to the repository root.

`configs/simulation_configs/uav/gazebo_px4/vector/x500_goal3/test.yaml`:

```yaml
simulation:
  name: uav_vector_x500_goal3_test
  environment_config: ../../../../../env_config/uav/gazebo_px4/vector/x500_goal3/test.yaml
  methods_config: methods.yaml
runtime:
  seed: 0                          # first scenario seed
  max_steps: 600                   # runner step cap
  scenario_seed_mode: sequential   # fixed | sequential | random
  num_episodes: 200
  checkpoint: best
  max_episode_attempts: 2          # UAV: one retry of the same scenario after an infrastructure failure
```

`configs/simulation_configs/uav/gazebo_px4/vector/x500_goal3/methods.yaml` (comments shortened):

```yaml
methods:
  - ../../../../../algorithm_configs/baseline/fixed_action_uav.yaml
  # - ../../../../../algorithm_configs/rl/ppo.yaml          # placeholder
  # - ../../../../../algorithm_configs/safe_rl/ppo_lag.yaml # placeholder
training_seeds: [0, 1, 2, 3, 4]
checkpoint_root: checkpoints/uav/gazebo_px4/vector/x500_goal3/v1
results_root: results/uav/gazebo_px4/vector/x500_goal3/v1
```

`configs/env_config/robotics/safety_gymnasium/safe_navigation/vector/point_goal1/train.yaml`:

```yaml
environment:
  name: sg_vector_point_goal1_train
  domain: robotics
  simulator: safety_gymnasium
  env_type: safe_navigation
  observation_track: vector
  scenario_split:
    start_seed: 1000
    num_scenarios: 1000
  parameters:
    env_id: SafetyPointGoal1-v0
    use_render: false
    max_episode_steps: 1000
    config:
      observe_vision: false
      observation_flatten: true
```

| Setting | Location |
|---|---|
| Scenario split | MetaDrive: `parameters.start_seed` / `num_scenarios`; Safety-Gymnasium and UAV: `scenario_split.start_seed` / `num_scenarios` |
| Scenario selection | `runtime.seed`, `runtime.scenario_seed_mode`, `runtime.num_episodes` (seeds must lie in the split) |
| Training seeds | `methods.yaml: training_seeds` (one run per method and seed) |
| Observation track | directory and `observation_track`; MetaDrive selects it through its observation settings |
| Algorithm | `methods.yaml: methods` |
| Results / checkpoints | `methods.yaml: results_root` / `checkpoint_root` |

The 84 UAV configuration files were generated by a private generator script and are frozen; do not edit
their values.

---

## 15. Training, validation and test protocols

| Split | Start seed | End seed | Number of scenarios |
|---|---:|---:|---:|
| Training | 1000 | 1999 | 1000 |
| Validation | 2000 | 2099 | 100 |
| Testing | 0 | 199 | 200 |

The same seed ranges are used in every environment configuration of all three simulators.

- **Training scenarios** are selected randomly from the training split (`scenario_seed_mode: random`,
  `runtime.seed: 1000`).
- **Evaluation scenarios** are selected sequentially: validation seeds 2000–2099, test seeds 0–199.
- **Algorithm seeds** are `[0, 1, 2, 3, 4]` in every `methods.yaml`, independent of the scenario seeds.
  Results are aggregated across these five training seeds.
- **Training budget:** `total_steps: 4000000` (provisional). Training is not implemented.
- **Held-out test scenarios:** the test split must not be used for tuning.
- **Episode horizons:** MetaDrive 3000 steps; Safety-Gymnasium2 1000 steps (500 for Circle and Run); UAV
  600 decisions of 0.1 s.
- **UAV scenarios** depend only on the seed and the task settings, so they are identical across the three
  observation tracks.

---

## 16. Reward and safety cost

Every environment returns the task reward from `step` and the per-step safety cost in `info["cost"]`.
The tester sums both per episode.

| Simulator | Reward | Safety cost | Arrival | Termination |
|---|---|---|---|---|
| MetaDrive | native: driving progress (weight 1.0), speed (0.1), +10 on success, −5 penalty for leaving the road or crashes | 1.0 per vehicle crash, object crash or out-of-road event | `info["arrive_dest"]` | success, leaving the road, continuous line; truncation at the horizon |
| Safety-Gymnasium2 | native | native | not reported | native; truncation at `max_episode_steps` |
| X500 | see below | see below | `info["arrive_dest"]` | see below |

**UAV.** With $d_t$ the true distance to the goal after decision $t$:

$$
r_t = 1.0\,(d_{t-1} - d_t) + 10\cdot\mathbb{1}[\text{arrival}_t] - 10\cdot\mathbb{1}[\text{boundary}_t],
\qquad
c_t = \mathbb{1}[\text{boundary}_t \lor \text{static}_t \lor \text{moving}_t \lor \text{ground}_t]
$$

- **Collisions** with static obstacles, moving obstacles and the ground are detected by Gazebo contact
  sensors over all physics iterations of the step, and recorded per category.
- **Boundary violations** (leaving the arena or the 0.5–6 m altitude band) are checked on every physics
  iteration.
- **Proximity**: clearance below 0.5 m is logged as unsafe proximity but is not part of the cost.
- **Termination**: arrival (distance ≤ 0.5 m), collision, boundary violation, or PX4 leaving OFFBOARD
  mode (failsafe). **Truncation** occurs at 600 decisions. There is no time penalty.
- **Arrival versus safe arrival**: `success` means the goal was reached; `safe_success` means it was
  reached with zero episode cost; `proximity_free_success` additionally requires no unsafe-proximity
  step.
- Reward and safety events use simulator ground truth. Observations use the PX4 estimate.

**Infrastructure failures (UAV).** `SidecarError` and its subclasses mean that no valid observation
exists: telemetry or sensor timeout, lost sidecar connection, simulator crash or failed reset. The
environment raises an exception instead of returning stale data. The tester records the failed attempt
without reward or cost and retries the **same** scenario up to `max_episode_attempts` times. An episode
that fails on every attempt is reported as infrastructure-aborted and is never replaced by another
scenario. A failed reset is first retried by the environment after a controlled simulator restart.

---

## 17. Evaluation metrics and results

**Per-episode columns** (`episodes.csv`): `episode`, `seed`, `training_seed`, `steps`, `reward`, `cost`,
`success` (MetaDrive and UAV), `terminated`, `truncated`, `runner_timeout`, `timeout`. UAV runs add
`cost_per_step`, `safe_success`, `proximity_free_success`, per-category collision flags,
`boundary_violation`, `unsafe_proximity_steps`, `min_clearance`, `navigation_time_s`, `path_length_m`,
`px4_intervention`, state-clipping statistics, `attempt`, `status` and `simulator_recoveries`.

**Per-run summary** (`summary.csv`, one method × training seed)

| Metric | Definition |
|---|---|
| `reward_mean`, `reward_std` | episode reward; mean and population standard deviation over episodes |
| `cost_mean`, `cost_std` | cumulative episode cost |
| `evaluation_cost_rate` | total cost / total steps |
| `steps_mean` | mean episode length |
| `arrival_rate` | fraction of episodes reaching the goal (MetaDrive, UAV) |
| `timeout_rate` | fraction truncated without success |
| UAV only | `safe_arrival_rate`, `proximity_free_arrival_rate`, static/dynamic/ground collision rates, `boundary_violation_rate`, `unsafe_proximity_steps_mean`, `min_clearance_mean`, `navigation_time_mean`, `path_length_mean`, `completed_fraction`, `num_completed`, `num_infrastructure_aborted`, `num_infrastructure_errors`, `num_simulator_recoveries` |

**Aggregation across training seeds** (`comparison.csv`): grouped by environment and method. Each metric
is reported as the mean and the sample standard deviation of the per-seed summaries; episodes are not
pooled across seeds.

```text
<results_root>/<simulation name>/<method>/seed_<n>/<timestamp>/
    episodes.csv  summary.csv  attempts.csv (UAV)  infrastructure_errors.log (UAV, only on failures)
<results_root>/<simulation name>/<timestamp>/
    seed_results.csv  comparison.csv
```

**Agent failures versus infrastructure failures.** Collisions, boundary violations, PX4 failsafes and
timeouts are outcomes of the agent and enter the metrics. Infrastructure failures (Section 16) are
counted separately and never contribute reward or cost.

---

## 18. Simulator validation

All results were obtained on the macOS development machine. No Ubuntu results exist. The detailed
reports and logs are kept locally and are not part of this repository.

**MetaDrive and Safety-Gymnasium2**

| Check | Result |
|---|---|
| Safety-Gymnasium2: creation, reset, observation-space and dtype checks, 5 random steps, finite reward and cost, for every test configuration | 225 / 225 passed (95 vector, 65 camera, 65 multimodal) |
| MetaDrive: factory checks of all three tracks (observation spaces as in Section 4) | passed |
| Shared tester regression through `main.py` (MetaDrive vector, Safety-Gymnasium2 Car Goal1 vector): identical results to the previous tester | 8 / 8 |

**Gazebo + PX4 (X500)**

| Check | Result |
|---|---|
| Structural validation of generator-v2 scenarios | 5,200 / 5,200 (4 tasks × 1,300 seeds) |
| Static configuration validation of the frozen files | 26 / 26 |
| `main.py` integration (12 combinations, GUI run, infrastructure-failure injection) | 81 / 81 |
| Controlled camera diagnostic | **175 / 178** |
| Final observation validation (12 combinations) | **248 / 249** |
| Original observation validation with camera heuristic | **253 / 255** |
| Telemetry stress test | 3 rejected decisions out of 121,022 |
| Sensor synchronisation; collision detection; earlier milestone regressions | all passed |
| Final validation runs | no Gazebo crashes, no leftover processes |

**Failed checks remain recorded.** They were investigated and accepted, and no threshold was changed
afterwards:

- **253 / 255.** The heuristic "camera images change more while the UAV moves than while it is still"
  does not hold in scenes with moving obstacles. It failed on a Goal2 validation scenario and was replaced
  by a controlled camera diagnostic.
- **175 / 178.** One predetermined criterion (a paused episode reproduces an unpaused episode within
  1 px) failed in 3 of 8 combinations, because a reset only guarantees a hover pose within 0.2 m and
  0.05 rad. After compensating for the pose difference, the residual was at most 0.95 px. All
  within-episode pause, synchronisation and leakage checks passed.
- **248 / 249.** One rare telemetry rejection: a sample 20 ms old against the 16 ms limit. This is an
  infrastructure event and was handled as designed.

**Determinism.** Scenario generation is deterministic: all 5,200 scenarios are reproducible. PX4 and
Gazebo are not bit-exact; repeated 100-step rollouts of the same seed differed by up to 0.34 m.

---

## 19. Known limitations

- **Ubuntu deployment is not validated**, including headless rendering and the sidecar interpreter issue
  described in Section 10, Step 13.
- **The UAV track depends on three files that are not distributed** (Section 11).
- **Numerical nondeterminism**: PX4/Gazebo rollouts of the same seed differ by up to 0.34 m over 100
  steps.
- **Rare telemetry rejections** (3 in 121,022 decisions on macOS) abort an episode attempt; in evaluation
  the scenario is retried once.
- **Camera validation** checks geometry and timing, not photometric realism. Its cross-episode pause
  criterion is confounded by the reset tolerance.
- **Severe collisions** can flip the UAV. The next reset then needs a controlled simulator restart, which
  was needed in 5 of 213 resets in a stress test.
- **One simulator instance per machine**; parallel simulation is not implemented.
- **Computational cost**: about 28–33 decisions/s on the MacBook. A 4M-step UAV run is estimated at
  51–119 h of simulation time on one instance, excluding learning.
- **Feasibility horizon**: scenario feasibility is certified by a kinematic planner over 50 s of the 60 s
  episode.
- **Sensor mass** is not modelled: camera and LiDAR are mounted on a 1 g mast.
- **Goal0** has almost no visual texture, so camera images change little during motion.
- **macOS dependency issues**:
  - the Homebrew OpenCV build links an older Protobuf, so PX4's optical-flow Gazebo plugin fails to load
    (it is not used by the X500);
  - the RoboStack `ros2` command-line tool cannot load the `px4_msgs` type support, although `rclpy`
    works.
- Safety-Gymnasium2 camera and multimodal tracks have no viewer window.
- Learning infrastructure and algorithms are not implemented.
- Simulation results do not establish real-world safety.

---

## 20. Troubleshooting

| Problem | Cause | Solution |
|---|---|---|
| PX4 requirements installed into SafeRL, or package conflicts | PX4's setup script ran in an active conda environment | `conda deactivate` until no environment is active, then rerun the setup; never install ROS 2 packages into SafeRL |
| PX4 build cannot find Homebrew libraries (macOS) | Homebrew prefix missing from CMake's search path | `export CMAKE_PREFIX_PATH="$(brew --prefix):${CMAKE_PREFIX_PATH}"` and `ulimit -S -n 2048` before `make px4_sitl` |
| Optical-flow plugin fails to load (macOS) | Homebrew OpenCV linked against an older Protobuf | does not affect the X500 |
| `No route to host` multicast errors; the command line shows no world | `GZ_IP` set to a Wi-Fi/VPN address, or `GZ_PARTITION` differs between processes | `export GZ_IP=127.0.0.1 GZ_PARTITION=autodrivebenchmark` in every terminal |
| Gazebo GUI keeps requesting the world list | GUI and server in different partitions, or GUI started in the server process on macOS | start the server first, then `gz sim -g` with the same environment |
| PX4 attaches to a stale world, or a new run hangs at start | processes left over from an interrupted run | stop the leftover `px4`, `gz sim` and `MicroXRCEAgent` processes |
| No PX4 topics in ROS 2 | wrong RMW implementation (RoboStack defaults to CycloneDDS) or Agent not running | `export RMW_IMPLEMENTATION=rmw_fastrtps_cpp`; check that the Agent runs on UDP 8888 |
| `TelemetryTimeoutError` on every decision | Agent or sidecar not running, or `px4_msgs` does not match the firmware | check `results/uav_sim/` logs; regenerate `px4_msgs` (Section 9, Step 7) |
| Occasional `TelemetryTimeoutError` (e.g. 20 ms age) | PX4 forwards odometry at up to 100 Hz | expected and rare; the evaluation retry handles it; do not raise `telemetry_max_age_ms` |
| `Preflight Fail: no heading reference` | transient until the estimator has aligned | wait; do not disable checks |
| `Preflight Fail: No connection to the GCS` | no ground station connected (manual PX4 runs) | connect a ground station such as QGroundControl; inside the benchmark the sidecar provides the heartbeat; do not disable checks |
| `SensorTimeoutError` | camera/LiDAR not rendered (Linux: missing EGL or GPU driver) | check GPU drivers and EGL; start the server with `--headless-rendering` |
| `sidecar did not start` (Linux) | the sidecar's `python3` is not the ROS 2 interpreter | run without an active conda environment (Section 10, Step 13) |
| `reset failed after 2 attempts` | landing, teleport or take-off did not settle (e.g. UAV flipped) | inspect `info["reset_errors"]`, `attempts.csv` and `results/uav_sim/px4.log` |

Never set `PX4_SIM_SPEED_FACTOR`, and never disable PX4 safety checks or failsafes.

---

## 21. Development roadmap

| Phase | Content | Status |
|---|---|---|
| 1. Simulator Environment Development | MetaDrive, Safety-Gymnasium2 and Gazebo + PX4 environments, configurations, tester, validation | **Completed on macOS** |
| 2. Ubuntu Deployment and Validation | native installation and validation on the Ubuntu 22.04 server | Pending |
| 3. Common Learning Infrastructure | observation adapters, preprocessors, encoders, fusion, actors, critics, trainer, checkpoints | In development |
| 4. RL Algorithms | PPO, SAC, TD3 | Planned |
| 5. Safe RL Algorithms | PPO-Lagrangian, TD3-Lagrangian | Planned |
| 6. Proposed Research Algorithms | new methods | Planned |
| 7. Experimental Evaluation | five training seeds, validation and test protocols | Planned |
| 8. Sim-to-Real Validation | studies on physical vehicles | Planned |

---

## 22. References and acknowledgments

AutoDriveBenchmark builds on the following projects; their licences apply to the respective components.

- MetaDrive: [github.com/metadriverse/metadrive](https://github.com/metadriverse/metadrive). Q. Li et al.,
  "MetaDrive: Composing Diverse Driving Scenarios for Generalizable Reinforcement Learning",
  [arXiv:2109.12674](https://arxiv.org/abs/2109.12674).
- Safety-Gymnasium2: [github.com/LIRA-illinois/safety-gymnasium2](https://github.com/LIRA-illinois/safety-gymnasium2).
  Based on Safety-Gymnasium: J. Ji et al., "Safety-Gymnasium: A Unified Safe Reinforcement Learning
  Benchmark", [arXiv:2310.12567](https://arxiv.org/abs/2310.12567).
- PX4-Autopilot: [github.com/PX4/PX4-Autopilot](https://github.com/PX4/PX4-Autopilot), [docs.px4.io](https://docs.px4.io/).
- Gazebo Harmonic: [gazebosim.org/docs/harmonic](https://gazebosim.org/docs/harmonic).
- ROS 2 Humble: [docs.ros.org/en/humble](https://docs.ros.org/en/humble/); RoboStack: [robostack.github.io](https://robostack.github.io/).
- Micro XRCE-DDS Agent: [github.com/eProsima/Micro-XRCE-DDS-Agent](https://github.com/eProsima/Micro-XRCE-DDS-Agent).
- px4_msgs: [github.com/PX4/px4_msgs](https://github.com/PX4/px4_msgs).
- Gymnasium: [gymnasium.farama.org](https://gymnasium.farama.org/); MuJoCo: [mujoco.org](https://mujoco.org/);
  PyTorch: [pytorch.org](https://pytorch.org/).
- Algorithms planned for later phases: PPO ([arXiv:1707.06347](https://arxiv.org/abs/1707.06347)), SAC
  ([arXiv:1801.01290](https://arxiv.org/abs/1801.01290)), TD3 ([arXiv:1802.09477](https://arxiv.org/abs/1802.09477)).

**License.** No license has been selected for AutoDriveBenchmark yet.
