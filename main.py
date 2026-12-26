
import os
import argparse

from pathlib import Path
from datetime import datetime
from pprint import pprint

from src.utils.config import load_simulation_configs
from src.utils.metrics import aggregate_results
from src.runners.trainer import train
from src.runners.tester import test, save_csv

current_path = os.path.relpath(__file__)


def main():

    parser = argparse.ArgumentParser(
        description="AutoDriveBenchmark"
    )

    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to the simulation configuration file"
    )

    parser.add_argument(
        "--mode",
        type=str,
        choices=["train", "test"],
        required=True,
        help="Execution mode: train or test"
    )

    parser.add_argument(
        "--render",
        type=str.lower,
        choices=["true", "false"],
        default=None,
        help="Override environment rendering"
    )

    args = parser.parse_args()

    # Load all experiments
    configs = load_simulation_configs(args.config)

    # Store experimental results
    results = []

    # Execute experiments sequentially
    for index, config in enumerate(configs):

        # Override rendering
        if args.render is not None:

            config["environment"]["parameters"]["use_render"] = (
                args.render == "true"
            )

        algorithm_name = config["algorithm"]["name"]
        training_seed = config["runtime"]["training_seed"]

        print("---Configuration---")
        pprint(config)

        print(
            f"File: {current_path}|"
            f"Run: {index + 1}/{len(configs)}|"
            f"Mode: {args.mode}|"
            f"Simulation: {config['simulation']['name']}|"
            f"Algorithm: {algorithm_name}|"
            f"Training Seed: {training_seed}"
        )

        # Training
        if args.mode == "train":

            train(config)

        # Testing
        elif args.mode == "test":

            result = test(config)

            if result is None:
                raise ValueError(
                    f"File: {current_path}|"
                    f"Algorithm: {algorithm_name}|"
                    f"No evaluation results returned."
                )

            results.append(result)

    # Aggregate experimental results
    if args.mode == "test" and results:

        summaries = aggregate_results(results)

        # Initialize result directory
        timestamp = datetime.now().strftime(
            "%Y%m%d_%H%M%S_%f"
        )

        simulation_name = configs[0]["simulation"]["name"]

        results_root = configs[0].get(
            "experiment", {}
        ).get("results_root", "results")

        result_dir = (
            Path(results_root)
            / simulation_name
            / timestamp
        )

        result_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        # Save individual training seed results
        save_csv(
            result_dir / "seed_results.csv",
            results
        )

        # Save aggregated algorithm results
        save_csv(
            result_dir / "comparison.csv",
            summaries
        )

        # Display final experimental results
        print("---Experimental Results---")

        for summary in summaries:
            pprint(summary)

        print(
            f"File: {current_path}|"
            f"Completed Runs: {len(results)}|"
            f"Compared Algorithms: {len(summaries)}"
        )

        print(
            f"File: {current_path}|"
            f"Results saved: {result_dir}"
        )


if __name__ == "__main__":
    main()
