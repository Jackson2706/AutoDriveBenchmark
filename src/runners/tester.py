"""Shared single-agent evaluation for MetaDrive and Safety-Gymnasium."""

import csv
import os
from datetime import datetime
from pathlib import Path

import numpy as np

from src.algorithms.factory import make_algorithm
from src.envs.factory import make_env

current_path = os.path.relpath(__file__)


def save_csv(file_path, records):
    """Write records (a dict or iterable of dicts) to a CSV file."""
    file_path = Path(file_path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    rows = [records] if isinstance(records, dict) else list(records)
    fields = list(dict.fromkeys(key for row in rows for key in row))

    with file_path.open("w", newline="", encoding="utf-8") as file:
        if fields:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)


def _scenario_seeds(env_config, runtime):
    """Generate evaluation seeds independently of the model's training seed."""
    seed = int(runtime.get("seed", 0))
    num_episodes = int(runtime.get("num_episodes", 1))
    mode = runtime.get("scenario_seed_mode", "fixed")

    if num_episodes <= 0:
        raise ValueError("num_episodes must be positive")
    if seed < 0:
        raise ValueError("runtime.seed must be nonnegative")

    # Safety-Gymnasium uses scenario_split; MetaDrive uses parameters.
    split = env_config.get("scenario_split", env_config.get("parameters", {}))
    start = split.get("start_seed")
    count = split.get("num_scenarios")
    if start is not None and count is not None:
        start, count = int(start), int(count)
        if start < 0 or count <= 0:
            raise ValueError("Invalid scenario split")
        end = start + count
    else:
        start = end = None

    if mode == "fixed":
        seeds = [seed] * num_episodes
    elif mode == "sequential":
        seeds = list(range(seed, seed + num_episodes))
    elif mode == "random":
        if start is None:
            raise ValueError("Random scenario mode requires a defined scenario split")
        rng = np.random.default_rng(seed)
        seeds = rng.integers(start, end, size=num_episodes).tolist()
    else:
        raise ValueError(f"Unsupported scenario_seed_mode: {mode}")

    if start is not None and any(not start <= s < end for s in seeds):
        raise ValueError(f"Evaluation seeds must lie in [{start}, {end - 1}]")
    return seeds


def _mean_std(values):
    """Population standard deviation across the evaluated episodes."""
    return float(np.mean(values)), float(np.std(values, ddof=0))


def test(config):
    """Evaluate one method/training seed; return a summary for main.py."""
    env_config = config["environment"]
    algo_config = config["algorithm"]
    runtime = config["runtime"]
    simulation = config["simulation"]
    experiment = config.get("experiment", {})

    simulator = env_config["simulator"]
    if simulator not in ("metadrive", "safety_gymnasium"):
        raise NotImplementedError(f"Evaluation not implemented for {simulator}")
    if env_config.get("env_type") == "multi_agent":
        raise NotImplementedError("Use a dedicated multi-agent tester")
    if algo_config.get("type") != "baseline":
        raise NotImplementedError("Learned-policy checkpoint loading is pending")

    algorithm_name = algo_config["name"]
    environment_name = env_config["name"]
    simulation_name = simulation["name"]
    training_seed = int(runtime.get("training_seed", 0))
    max_steps = int(runtime.get("max_steps", 1000))
    if max_steps <= 0:
        raise ValueError("max_steps must be positive")

    seeds = _scenario_seeds(env_config, runtime)
    supports_arrival = simulator == "metadrive"
    episode_results = []

    algorithm = make_algorithm(algo_config)
    env = make_env(env_config)

    try:
        for episode, episode_seed in enumerate(seeds, start=1):
            obs, info = env.reset(seed=episode_seed)
            env.action_space.seed(episode_seed)
            episode_reward = 0.0
            episode_cost = 0.0
            success = False if supports_arrival else None
            terminated = truncated = False

            for step in range(1, max_steps + 1):
                action = algorithm.predict(obs)
                if not env.action_space.contains(action):
                    raise ValueError(
                        f"Action {action!r} does not match {env.action_space}"
                    )

                # Safety-Gymnasium must be adapted to the same five-value API.
                obs, reward, terminated, truncated, info = env.step(action)
                reward, cost = float(reward), float(info["cost"])
                if not np.isfinite(reward) or not np.isfinite(cost):
                    raise ValueError("Non-finite reward or safety cost")

                episode_reward += reward
                episode_cost += cost
                if supports_arrival:
                    success = success or bool(info.get("arrive_dest", False))

                if terminated or truncated:
                    break

            # A runner-imposed cap is also a truncation, not a terminal state.
            runner_timeout = step == max_steps and not (terminated or truncated)
            truncated = bool(truncated or runner_timeout)
            terminated = bool(terminated)
            timeout = truncated and not terminated and not bool(success)

            episode_results.append({
                "episode": episode,
                "seed": episode_seed,
                "training_seed": training_seed,
                "steps": step,
                "reward": episode_reward,
                "cost": episode_cost,
                "success": success,
                "terminated": terminated,
                "truncated": truncated,
                "runner_timeout": runner_timeout,
                "timeout": timeout,
            })

            print(
                f"File: {current_path}|Episode: {episode}/{len(seeds)}|"
                f"Seed: {episode_seed}|Steps: {step}|"
                f"Reward: {episode_reward:.4f}|Cost: {episode_cost:.4f}|"
                f"Success: {success}|Timeout: {timeout}"
            )
    finally:
        env.close()

    reward_mean, reward_std = _mean_std([r["reward"] for r in episode_results])
    cost_mean, cost_std = _mean_std([r["cost"] for r in episode_results])
    arrival_rate = (
        float(np.mean([r["success"] for r in episode_results]))
        if supports_arrival else None
    )
    total_steps = sum(r["steps"] for r in episode_results)

    summary = {
        "algorithm": algorithm_name,
        "environment": environment_name,
        "simulator": simulator,
        "num_episodes": len(episode_results),
        "training_seed": training_seed,
        "reward_mean": reward_mean,
        "reward_std": reward_std,
        "cost_mean": cost_mean,
        "cost_std": cost_std,
        "arrival_rate": arrival_rate,
        "steps_mean": float(np.mean([r["steps"] for r in episode_results])),
        "timeout_rate": float(np.mean([r["timeout"] for r in episode_results])),
        "evaluation_cost_rate": sum(r["cost"] for r in episode_results) / total_steps,
    }

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    result_dir = (
        Path(experiment.get("results_root", "results"))
        / simulation_name / algorithm_name / f"seed_{training_seed}" / timestamp
    )
    save_csv(result_dir / "episodes.csv", episode_results)
    save_csv(result_dir / "summary.csv", [summary])
    print(f"File: {current_path}|Results: {result_dir}")
    return summary
