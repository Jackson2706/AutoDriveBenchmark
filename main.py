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

    # Runable configuration
    runtime = config["runtime"]
    seed = runtime["seed"]
    max_steps = runtime["max_steps"]
    action = runtime["action"]

    # Create environment
    env = make_env(config["environment"])

    try:
        obs, info = env.reset(seed=seed)
        print("Observation space:", env.observation_space)
        print("Action space:", env.action_space)
        print("Initial observation:", obs.shape)

        for step in range(max_steps):
            obs, reward, terminated, truncated, info = (
                env.step(actions=action)
            )

            if step % 20 == 0:
                print(f"Simuation step: {step}")

            if terminated or truncated:
                print("Eposode finished.")
                break
    finally:
        env.close()



if __name__ == "__main__":
    main()