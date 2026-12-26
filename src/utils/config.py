
import os
import copy
import yaml

from pathlib import Path

current_path = os.path.relpath(__file__)


def load_config(config_path):

    path = Path(config_path)

    with path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if not isinstance(config, dict):
        raise ValueError(
            f"File: {current_path}|"
            f"Invalid configuration: {path}"
        )

    return config


def load_simulation_configs(config_path):

    path = Path(config_path).resolve()

    config = load_config(path)
    simulation = config["simulation"]

    # Load environment configuration
    env_path = (
        path.parent / simulation["environment_config"]
    ).resolve()

    env_config = load_config(env_path)

    # Load multiple methods
    if "methods_config" in simulation:

        methods_path = (
            path.parent / simulation["methods_config"]
        ).resolve()

        methods_config = load_config(methods_path)

        algorithm_paths = [
            (methods_path.parent / method).resolve()
            for method in methods_config["methods"]
        ]

        training_seeds = methods_config["training_seeds"]

    # Support previous single-method configuration
    else:

        methods_config = {}

        algorithm_paths = [
            (path.parent / simulation["algorithm_config"]).resolve()
        ]

        training_seeds = [
            config["runtime"].get("training_seed", 0)
        ]

    simulation_configs = []

    # Prepare configuration for each method and seed
    for algorithm_path in algorithm_paths:

        algo_config = load_config(algorithm_path)

        for training_seed in training_seeds:

            runtime = copy.deepcopy(config["runtime"])
            runtime["training_seed"] = training_seed

            run_config = {
                "simulation": copy.deepcopy(simulation),
                "environment": copy.deepcopy(
                    env_config["environment"]
                ),
                "algorithm": copy.deepcopy(
                    algo_config["algorithm"]
                ),
                "runtime": runtime,
                "experiment": copy.deepcopy(methods_config)
            }

            simulation_configs.append(run_config)

    if not simulation_configs:
        raise ValueError(
            f"File: {current_path}|"
            f"No experiments configured."
        )

    print(
        f"File: {current_path}|"
        f"Loaded simulation: {simulation['name']}|"
        f"Methods: {len(algorithm_paths)}|"
        f"Training Seeds: {training_seeds}|"
        f"Total Runs: {len(simulation_configs)}"
    )

    return simulation_configs


def load_simulation_config(config_path):

    configs = load_simulation_configs(config_path)

    if len(configs) != 1:
        raise ValueError(
            f"File: {current_path}|"
            f"Multiple experiments configured.|"
            f"Use load_simulation_configs() instead."
        )

    return configs[0]
