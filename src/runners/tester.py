"""Shared single-agent evaluation for MetaDrive, Safety-Gymnasium and the UAV (gazebo_px4) tasks.

Infrastructure failures (UAV): an environment may declare `infrastructure_errors` (exception
types meaning "no valid observation exists", e.g. X500Env: telemetry/sensor timeouts, sidecar
communication loss, simulator crash, failed reset). Such an attempt is recorded with its scenario
seed, episode index, attempt number and error, without reward or cost, and the SAME scenario is
retried at most runtime.max_episode_attempts times (default 1 = no retry). An episode whose
attempts all fail is reported as infrastructure-aborted, never replaced by another scenario.
Environments that declare nothing (MetaDrive, Safety-Gymnasium) behave exactly as before.
"""

import csv
import os
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np

from src.algorithms.factory import make_algorithm
from src.envs.factory import make_env
from src.utils.metrics import uav_episode_metrics, uav_run_summary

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
    """Population standard deviation across the evaluated episodes (None if no episode)."""
    if not values:
        return None, None
    return float(np.mean(values)), float(np.std(values, ddof=0))


def _run_episode(env, algorithm, episode_seed, max_steps, supports_arrival):
    """One episode; returns (row, last_info). Exceptions propagate to the caller."""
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
    return {
        "steps": step,
        "reward": episode_reward,
        "cost": episode_cost,
        "success": success,
        "terminated": terminated,
        "truncated": truncated,
        "runner_timeout": runner_timeout,
        "timeout": timeout,
    }, info


def test(config):
    """Evaluate one method/training seed; return a summary for main.py."""
    env_config = config["environment"]
    algo_config = config["algorithm"]
    runtime = config["runtime"]
    simulation = config["simulation"]
    experiment = config.get("experiment", {})

    simulator = env_config["simulator"]
    if simulator not in ("metadrive", "safety_gymnasium", "gazebo_px4"):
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
    max_attempts = int(runtime.get("max_episode_attempts", 1))
    if max_attempts < 1:
        raise ValueError("max_episode_attempts must be >= 1")

    seeds = _scenario_seeds(env_config, runtime)
    supports_arrival = simulator in ("metadrive", "gazebo_px4")
    is_uav = simulator == "gazebo_px4"
    if is_uav:
        horizon = env_config["parameters"].get("max_episode_steps")
        if horizon is not None and int(horizon) != max_steps:
            print(f"File: {current_path}|NOTE: runtime.max_steps {max_steps} != environment "
                  f"max_episode_steps {horizon} (runner cap = truncation)")
    episode_results = []
    attempt_log = []

    algorithm = make_algorithm(algo_config)
    env = make_env(env_config)
    infra_errors = tuple(getattr(env, "infrastructure_errors", ()))

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    result_dir = (
        Path(experiment.get("results_root", "results"))
        / simulation_name / algorithm_name / f"seed_{training_seed}" / timestamp
    )

    try:
        for episode, episode_seed in enumerate(seeds, start=1):
            for attempt in range(1, max_attempts + 1):
                restarts0 = getattr(env, "n_restarts", 0)
                try:
                    row, info = _run_episode(env, algorithm, episode_seed, max_steps, supports_arrival)
                except infra_errors as e:
                    # No valid observation exists: record the attempt, never fabricate reward/cost.
                    failure = {
                        "episode": episode, "seed": episode_seed, "training_seed": training_seed,
                        "attempt": attempt, "status": "infrastructure_error",
                        "steps": None, "reward": None, "cost": None,
                        "error_type": type(e).__name__, "error": str(e),
                        "simulator_recoveries": getattr(env, "n_restarts", 0) - restarts0,
                    }
                    attempt_log.append(failure)
                    result_dir.mkdir(parents=True, exist_ok=True)
                    with (result_dir / "infrastructure_errors.log").open("a", encoding="utf-8") as f:
                        f.write(f"episode {episode} seed {episode_seed} attempt {attempt}/{max_attempts}\n")
                        f.write(traceback.format_exc() + "\n")
                    print(f"File: {current_path}|Episode: {episode}/{len(seeds)}|Seed: {episode_seed}|"
                          f"Attempt: {attempt}/{max_attempts}|INFRASTRUCTURE ERROR: {type(e).__name__}: {e}")
                    continue

                record = {
                    "episode": episode,
                    "seed": episode_seed,
                    "training_seed": training_seed,
                    **row,
                }
                if infra_errors:
                    record.update(attempt=attempt, status="completed",
                                  simulator_recoveries=getattr(env, "n_restarts", 0) - restarts0)
                if is_uav:
                    record["cost_per_step"] = row["cost"] / row["steps"]
                    record.update(uav_episode_metrics(
                        info, row["steps"], env_config["parameters"].get("decision_interval", 0.1)))
                episode_results.append(record)
                attempt_log.append(record)

                print(
                    f"File: {current_path}|Episode: {episode}/{len(seeds)}|"
                    f"Seed: {episode_seed}|Steps: {row['steps']}|"
                    f"Reward: {row['reward']:.4f}|Cost: {row['cost']:.4f}|"
                    f"Success: {row['success']}|Timeout: {row['timeout']}"
                )
                break
    finally:
        env.close()

    reward_mean, reward_std = _mean_std([r["reward"] for r in episode_results])
    cost_mean, cost_std = _mean_std([r["cost"] for r in episode_results])
    arrival_rate = (
        float(np.mean([r["success"] for r in episode_results]))
        if supports_arrival and episode_results else None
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
        "steps_mean": _mean_std([r["steps"] for r in episode_results])[0],
        "timeout_rate": _mean_std([r["timeout"] for r in episode_results])[0],
        "evaluation_cost_rate": (sum(r["cost"] for r in episode_results) / total_steps
                                 if total_steps else None),
    }
    if is_uav:
        summary["num_planned_episodes"] = len(seeds)
        summary.update(uav_run_summary(episode_results, attempt_log, len(seeds)))

    save_csv(result_dir / "episodes.csv", episode_results)
    if infra_errors:
        save_csv(result_dir / "attempts.csv", attempt_log)
    save_csv(result_dir / "summary.csv", [summary])
    print(f"File: {current_path}|Results: {result_dir}")
    return summary
