
import os
import argparse
from pprint import pprint

from src.utils.config import load_simulation_config
from src.runners.trainer import train
from src.runners.tester import test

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

    args = parser.parse_args()

    # Load the configuration
    config = load_simulation_config(args.config)
    print("---Configuration---")
    pprint(config)

    # Logging
    print(
        f"File: {current_path}|"
        f"Mode: {args.mode}|"
        f"Simulation: {config['simulation']['name']}"
    )

    # Execute simulation
    if args.mode == "train":
        train(config)

    elif args.mode == "test":
        test(config)


if __name__ == "__main__":
    main()
