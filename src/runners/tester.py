
import os

from src.envs.factory import make_env
from src.algorithms.factory import make_algorithm

current_path = os.path.relpath(__file__)


def test(config):

    runtime = config["runtime"]
    seed = runtime["seed"]
    max_steps = runtime["max_steps"]

    env_type = config["environment"].get("env_type", "standard")
    is_multi_agent = env_type == "multi_agent"

    # Initialize environment and algorithm
    algorithm = make_algorithm(config["algorithm"])
    env = make_env(config["environment"])

    try:

        obs, info = env.reset(seed=seed)

        print(
            f"File: {current_path}|"
            f"Started testing|Seed: {seed}|"
            f"Max Steps: {max_steps}"
        )

        for step in range(max_steps):

            # Generate actions
            if is_multi_agent:
                action = {
                    agent_id: algorithm.predict(obs[agent_id])
                    for agent_id in env.agents
                }
            else:
                action = algorithm.predict(obs)

            # Execute simulation
            obs, reward, terminated, truncated, info = (
                env.step(action)
            )

            if step % 20 == 0:
                print(
                    f"File: {current_path}|"
                    f"Step: {step}|Reward: {reward}"
                )

            # Check termination
            if is_multi_agent:
                done = (
                    terminated.get("__all__", False)
                    or truncated.get("__all__", False)
                    or len(env.agents) == 0
                )
            else:
                done = terminated or truncated

            if done:
                print(
                    f"File: {current_path}|"
                    f"Episode finished|Step: {step}"
                )
                break

    finally:

        env.close()

        print(
            f"File: {current_path}|Environment closed."
        )
