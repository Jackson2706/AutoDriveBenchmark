
import os

current_path = os.path.relpath(__file__)


def make_algorithm(algo_config):

    name = algo_config["name"]
    algo_type = algo_config["type"]
    parameter = algo_config["parameters"]

    if algo_type == "baseline":

        if name == "fixed_action":

            from src.algorithms.baseline.fixed_action import FixedAction
            algorithm = FixedAction(parameter)

        elif name == "goal_seeking":

            from src.algorithms.baseline.goal_seeking import GoalSeeking
            algorithm = GoalSeeking(parameter)

        else:
            raise ValueError(
                f"File: {current_path}|"
                f"Algorithm Type: {algo_type}|"
                f"Unsupported algorithm: {name}."
            )

    elif algo_type in ["rl", "safe_rl"]:

        raise NotImplementedError(
            f"File: {current_path}|"
            f"Algorithm Type: {algo_type}|"
            f"Algorithm not implemented yet: {name}."
        )

    else:

        raise ValueError(
            f"File: {current_path}|"
            f"Unsupported algorithm type: {algo_type}."
        )

    print(
        f"File: {current_path}|"
        f"Created algorithm: {algo_type}/{name}|"
        f"Class: {type(algorithm).__name__}"
    )

    return algorithm
