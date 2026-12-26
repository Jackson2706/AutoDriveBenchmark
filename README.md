# AutoDriveBenchmark

A configuration-driven research framework for reinforcement learning (RL) and safe reinforcement learning (Safe RL) in autonomous driving and unmanned aerial vehicle (UAV) environments.

The project separates environments, algorithms, and simulation settings to support reproducible experiments and comparisons between existing methods and future research algorithms.

## Installation

Run the following commands from the project root unless otherwise indicated.

### 1. Python environment

```bash
conda create -n SafeRL python=3.12 -y
conda activate SafeRL
python -m pip install --upgrade pip
python -m pip install numpy pyyaml
```

If the `SafeRL` environment already exists, activate it instead of creating it again.

### 2. Car — MetaDrive

[MetaDrive](https://github.com/metadriverse/metadrive) is the driving simulator. Version 0.5.0 is the version used in the initial development test.

**macOS (MacBook):**

```bash
python -m pip install metadrive-simulator==0.5.0
```

**Linux server with NVIDIA CUDA (optional CUDA image support):**

```bash
python -m pip install "metadrive-simulator[cuda]==0.5.0"
```

The standard package is sufficient for vector observations and CPU simulation. The CUDA extra is for GPU-based image observations; it does not make the physics simulation run on CUDA. See the [MetaDrive installation guide](https://metadrive-simulator.readthedocs.io/en/latest/install.html) for driver and graphics requirements.

### 3. UAV — gym-pybullet-drones

[gym-pybullet-drones](https://github.com/learnsyslab/gym-pybullet-drones) is the planned UAV simulator. Its integration into the benchmark is in development.

Clone the dependency:

```bash
mkdir -p dependencies
cd dependencies
git clone https://github.com/learnsyslab/gym-pybullet-drones.git
cd gym-pybullet-drones
```

**macOS:**

```bash
# Install Xcode Command Line Tools if not already installed.
# xcode-select --install
CFLAGS="-Dfdopen=fdopen" python -m pip install pybullet --no-cache-dir
python -m pip install -e .
```

**Ubuntu server:**

```bash
sudo apt install build-essential
python -m pip install -e .
```

Return to the project root:

```bash
cd ../..
```

For reproducible experiments, record the dependency's Git commit with `git -C dependencies/gym-pybullet-drones rev-parse HEAD`.

### 4. RL and Safe RL dependencies

PyTorch will be used for the planned learning algorithms.

**macOS:**

```bash
python -m pip install torch
```

**NVIDIA CUDA server:** select the appropriate PyTorch wheel using the [official installation guide](https://pytorch.org/get-started/locally/).

## Project structure

```text
AutoDriveBenchmark/
├── main.py
├── configs/
│   ├── env_config/
│   │   ├── car/metadrive/
│   │   └── uav/
│   ├── algorithm_configs/
│   │   ├── baseline/
│   │   ├── rl/
│   │   └── safe_rl/
│   └── simulation_configs/
│       ├── car/
│       └── uav/
├── src/
│   ├── envs/
│   │   └── factory.py
│   ├── algorithms/
│   │   ├── factory.py
│   │   └── baseline/
│   ├── runners/
│   │   ├── trainer.py
│   │   └── tester.py
│   └── utils/
│       └── config.py
└── dependencies/               # Optional local simulator sources
```

| Configuration directory | Responsibility |
| --- | --- |
| `env_config/` | Simulator, road geometry, traffic, hazards and vehicle dynamics |
| `algorithm_configs/` | Algorithm selection and hyperparameters |
| `simulation_configs/` | References to environment and algorithm YAML files, seed and execution limits |

Referenced YAML paths are relative to the simulation configuration file.

## Usage

### Test mode

Run a simulation using the fixed-action baseline:

```bash
python main.py --mode test --config configs/simulation_configs/car/test_straight.yaml
```

Other examples:

```bash
python main.py --mode test --config configs/simulation_configs/car/test_safety_high.yaml
python main.py --mode test --config configs/simulation_configs/car/test_dynamics_heavy.yaml
```

The tester receives observations, rewards and termination signals from the simulator. The fixed-action baseline does not learn.

### Train mode (planned)

The `--mode train` interface exists, but training algorithms are not implemented yet. Training with the fixed-action baseline is intentionally unsupported.

## Environment presets

| MetaDrive category | Prepared configurations |
| --- | ---: |
| Individual roads | 13 |
| Composite roads | 5 |
| Traffic | 7 |
| Safety-critical | 5 |
| Vehicle dynamics | 7 |
| Multi-agent | 6 |
| Real-world demo scenarios | 2 |
| **Total** | **45** |

The straight-road end-to-end test has been run successfully. The remaining presets require individual runtime validation. Custom research scenarios and UAV integration are not included in this count.

## Algorithms

| Category | Methods | Status |
| --- | --- | --- |
| Basic baseline | Fixed Action | Implemented |
| Basic baseline | Random Action | Planned |
| RL | PPO, SAC, TD3 | Planned |
| Safe RL | PPO-Lagrangian, CPO, SAC-Lagrangian | Planned |
| Proposed | New research methods | Future work |

## References

- [MetaDrive](https://github.com/metadriverse/metadrive)
- [gym-pybullet-drones](https://github.com/learnsyslab/gym-pybullet-drones)
- [PyTorch](https://pytorch.org/)
- [PPO](https://arxiv.org/abs/1707.06347)
- [CPO](https://arxiv.org/abs/1705.10528)
