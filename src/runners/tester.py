
import os

from src.envs.factory import make_env
from src.algorithms.factory import make_algorithm
import csv
import numpy as np

from pathlib import Path
from datetime import datetime

current_path = os.path.relpath(__file__)



def test(config):

    # Load configuration
    runtime = config["runtime"]

    seed = runtime["seed"]
    max_steps = runtime["max_steps"]
    num_episodes = runtime.get("num_episodes", 10)

    env_type = config["environment"].get(
        "env_type", "standard"
    )

    # Preserve existing multi-agent testing
    if env_type == "multi_agent":
        return test_multi_agent(config)

    if num_episodes <= 0 or max_steps <= 0:
        raise ValueError(
            f"File: {current_path}|"
            f"Invalid evaluation configuration."
        )

    # Initialize environment and algorithm
    algorithm = make_algorithm(config["algorithm"])
    env = make_env(config["environment"])

    episode_results = []

    try:

        print(
            f"File: {current_path}|"
            f"Started testing|"
            f"Episodes: {num_episodes}|"
            f"Max Steps: {max_steps}"
        )

        scenario_seed_mode = runtime.get(
            "scenario_seed_mode", "fixed"
        )
        for episode in range(num_episodes):
            if scenario_seed_mode == "sequential":
                episode_seed = seed + episode

            elif scenario_seed_mode == "fixed":
                episode_seed = seed

            else:
                raise ValueError(
                    f"File: {current_path}|"
                    f"Unsupported scenario seed mode: "
                    f"{scenario_seed_mode}"
                )
            obs, info = env.reset(seed=seed)

            episode_reward = 0.0
            episode_cost = 0.0
            episode_steps = 0
            success = False

            for step in range(max_steps):

                action = algorithm.predict(obs)

                obs, reward, terminated, truncated, info = (
                    env.step(action)
                )

                # Accumulate evaluation metrics
                episode_reward += float(reward)
                episode_cost += float(info["cost"])
                episode_steps += 1

                success = bool(info["arrive_dest"])

                if terminated or truncated:
                    break

            # Store episode results
            result = {
                "episode": episode + 1,
                "seed": episode_seed,
                "training_seed": runtime.get("training_seed", 0),
                "steps": episode_steps,
                "reward": episode_reward,
                "cost": episode_cost,
                "success": int(success)
            }

            episode_results.append(result)

            print(
                f"File: {current_path}|"
                f"Episode: {episode + 1}/{num_episodes}|"
                f"Reward: {episode_reward:.4f}|"
                f"Cost: {episode_cost:.4f}|"
                f"Success: {success}|"
                f"Steps: {episode_steps}"
            )

    finally:

        env.close()

    # Collect evaluation results
    rewards = [r["reward"] for r in episode_results]
    costs = [r["cost"] for r in episode_results]
    successes = [r["success"] for r in episode_results]
    steps = [r["steps"] for r in episode_results]

    # Calculate final metrics
    summary = {
        "algorithm": config["algorithm"]["name"],
        "environment": config["environment"]["name"],
        "num_episodes": num_episodes,
        "reward_mean": float(np.mean(rewards)),
        "reward_std": float(np.std(rewards)),
        "cost_mean": float(np.mean(costs)),
        "cost_std": float(np.std(costs)),
        "arrival_rate": float(np.mean(successes)),
        "steps_mean": float(np.mean(steps))
    }

    # Create result directory
    simulation_name = config["simulation"]["name"]
    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    result_dir = (
        Path("results")
        / simulation_name
        / timestamp
    )

    result_dir.mkdir(parents=True, exist_ok=True)

    # Save episode results
    save_csv(
        result_dir / "episodes.csv",
        episode_results
    )

    # Save summary results
    save_csv(
        result_dir / "summary.csv",
        [summary]
    )

    # Print final evaluation results
    print(
        f"File: {current_path}|"
        f"Evaluation completed"
    )

    print(
        f"File: {current_path}|"
        f"Average Reward Return: "
        f"{summary['reward_mean']:.4f} ± "
        f"{summary['reward_std']:.4f}"
    )

    print(
        f"File: {current_path}|"
        f"Average Cost Return: "
        f"{summary['cost_mean']:.4f} ± "
        f"{summary['cost_std']:.4f}"
    )

    print(
        f"File: {current_path}|"
        f"Arrival Rate: "
        f"{summary['arrival_rate']:.2%}"
    )

    print(
        f"File: {current_path}|"
        f"Results saved: {result_dir}"
    )

    return summary


def save_csv(file_path, records):

    with open(
        file_path, "w", newline="", encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(records[0].keys())
        )

        writer.writeheader()
        writer.writerows(records)
