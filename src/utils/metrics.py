
import os
import numpy as np

current_path = os.path.relpath(__file__)


def aggregate_results(results):

    grouped_results = {}

    # Group results by algorithm
    for result in results:

        algorithm = result["algorithm"]

        if algorithm not in grouped_results:
            grouped_results[algorithm] = []

        grouped_results[algorithm].append(result)

    summaries = []

    for algorithm, runs in grouped_results.items():

        num_seeds = len(runs)

        summary = {
            "algorithm": algorithm,
            "num_seeds": num_seeds
        }

        metrics = {
            "reward": "reward_mean",
            "cost": "cost_mean",
            "arrival_rate": "arrival_rate"
        }

        for name, key in metrics.items():

            values = np.array(
                [run[key] for run in runs],
                dtype=np.float64
            )

            summary[f"{name}_mean"] = float(
                np.mean(values)
            )

            summary[f"{name}_std"] = (
                float(np.std(values, ddof=1))
                if num_seeds > 1
                else None
            )

        summaries.append(summary)

        print(
            f"File: {current_path}|"
            f"Algorithm: {algorithm}|"
            f"Aggregated Seeds: {num_seeds}"
        )

    return summaries
