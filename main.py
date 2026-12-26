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
    env_type = config["environment"].get(
        "env_type", "standard"
    )
    is_multi_agent = env_type == "multi_agent"
    env = make_env(config["environment"])

    try:
        obs, info = env.reset(seed=seed)

        for step in range(max_steps):

            if is_multi_agent:
                actions = {
                    agent_id: action.copy()
                    for agent_id in env.agents.keys()
                }
            else:
                actions = action
            obs, reward, terminated, truncated, info = (
                env.step(actions=actions)
            )

            if step % 20 == 0:
                print(f"Simuation step: {step}")

                if is_multi_agent:
                    print("Active agents: ", len(env.agents))

            if is_multi_agent:
                done = (
                    terminated.get("__all__", False)
                    or truncated.get("__all__", False)
                    or len(env.agents) == 0
                )
            else:
                done = terminated or truncated
            if done:
                print("Eposode finished.")
                break
    finally:
        env.close()



if __name__ == "__main__":
    main()