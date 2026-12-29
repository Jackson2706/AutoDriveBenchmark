import os

from src.core.registries import ALGORITHM_REGISTRY
from src.algorithms.registration import register_algorithms


current_path = os.path.relpath(__file__)


register_algorithms(ALGORITHM_REGISTRY)


def make_algorithm(algo_config):

    name = algo_config["name"]
    algo_type = algo_config["type"]
    parameters = algo_config["parameters"]

    key = f"{algo_type}/{name}"

    algorithm = ALGORITHM_REGISTRY.build(
        key,
        parameters
    )

    print(
        f"File: {current_path}|"
        f"Created algorithm: {key}|"
        f"Class: {type(algorithm).__name__}"
    )

    return algorithm