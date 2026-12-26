import argparse
from pprint import pprint
from src.utils.config import load_config
from src.envs.factory import make_env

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

    # Load the configuration
    config = load_config(args.config)
    print("---Configuation---")
    pprint(config)

    # Create environment
    env = make_env(config["environment"])

    try:

        print("Environment type:", type(env).__name__)
        print("Observation space:", env.observation_space)
        print("Action space:", env.action_space)

    finally:

        env.close()



if __name__ == "__main__":
    main()