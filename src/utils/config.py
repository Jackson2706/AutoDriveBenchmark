
import os
from pathlib import Path
import yaml

current_path = os.path.relpath(__file__)


def load_config(config_path):

    path = Path(config_path)

    with path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if not isinstance(config, dict):
        raise ValueError(
            f"File: {current_path}|"
            f"Invalid configuration: {path}."
        )

    return config


def load_simulation_config(config_path):

    path = Path(config_path).resolve()

    config = load_config(path)
    simulation = config["simulation"]

    # Resolve configuration paths
    env_path = (
        path.parent / simulation["environment_config"]
    ).resolve()

    algo_path = (
        path.parent / simulation["algorithm_config"]
    ).resolve()

    # Load environment and algorithm configurations
    env_config = load_config(env_path)
    algo_config = load_config(algo_path)

    print(
        f"File: {current_path}|"
        f"Loaded simulation: {simulation['name']}"
    )

    return {
        "simulation": simulation,
        "environment": env_config["environment"],
        "algorithm": algo_config["algorithm"],
        "runtime": config["runtime"]
    }
