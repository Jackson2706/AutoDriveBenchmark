import argparse
from pprint import pprint
from src.utils.config import load_config


def main():
    parser = argparse.ArgumentParser(
        description="AutoDriveBenchmark"
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to the configuration file"
    )

    args = parser.parse_args()
    config = load_config(args.config)
    pprint(config)


if __name__ == "__main__":
    main()