
import os

current_path = os.path.relpath(__file__)


def train(config):

    algorithm_name = config["algorithm"]["name"]
    algorithm_type = config["algorithm"]["type"]

    if algorithm_type == "baseline":

        raise ValueError(
            f"File: {current_path}|"
            f"Algorithm: {algorithm_name}|"
            f"Baseline does not support training."
        )

    raise NotImplementedError(
        f"File: {current_path}|"
        f"Algorithm: {algorithm_name}|"
        f"Training is not implemented yet."
    )
