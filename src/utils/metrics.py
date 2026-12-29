"""Aggregate per-run evaluation summaries across independent training seeds."""

from collections import defaultdict

import numpy as np


def summarize_metric(results, key):
    """Mean and sample SD across runs; missing metrics remain None."""
    values = [float(r[key]) for r in results if r.get(key) is not None]
    if not values:
        return None, None
    if not np.all(np.isfinite(values)):
        raise ValueError(f"Non-finite values for metric: {key}")
    mean = float(np.mean(values))
    std = float(np.std(values, ddof=1)) if len(values) > 1 else None
    return mean, std


def aggregate_results(results):
    """Group runs by environment and algorithm; do not pool episodes."""
    groups = defaultdict(list)
    for result in results:
        if not isinstance(result, dict):
            raise TypeError("Every evaluation result must be a summary dictionary")
        key = (result.get("environment"), result["algorithm"])
        groups[key].append(result)

    summaries = []
    for (environment, algorithm), runs in groups.items():
        seeds = [r["training_seed"] for r in runs if r.get("training_seed") is not None]
        if len(seeds) != len(set(seeds)):
            raise ValueError(f"Duplicate training seeds: {environment}/{algorithm}")

        reward_mean, reward_std = summarize_metric(runs, "reward_mean")
        cost_mean, cost_std = summarize_metric(runs, "cost_mean")
        arrival_mean, arrival_std = summarize_metric(runs, "arrival_rate")
        steps_mean, steps_std = summarize_metric(runs, "steps_mean")
        timeout_mean, timeout_std = summarize_metric(runs, "timeout_rate")
        cost_rate_mean, cost_rate_std = summarize_metric(runs, "evaluation_cost_rate")

        summary = {
            "algorithm": algorithm,
            "environment": environment,
            "num_seeds": len(runs),
            "reward_mean": reward_mean,
            "reward_std": reward_std,
            "cost_mean": cost_mean,
            "cost_std": cost_std,
            "arrival_rate_mean": arrival_mean,
            "arrival_rate_std": arrival_std,
            "steps_mean": steps_mean,
            "steps_std": steps_std,
            "timeout_rate_mean": timeout_mean,
            "timeout_rate_std": timeout_std,
            "evaluation_cost_rate_mean": cost_rate_mean,
            "evaluation_cost_rate_std": cost_rate_std,
        }
        # Simulator-specific metrics: only columns some run actually reports (never filled with 0).
        for key in OPTIONAL_SUMMARY_METRICS:
            if any(r.get(key) is not None for r in runs):
                summary[f"{key}_mean"], summary[f"{key}_std"] = summarize_metric(runs, key)
        for key in COUNT_SUMMARY_METRICS:
            if any(key in r for r in runs):
                summary[f"{key}_total"] = int(sum(int(r.get(key) or 0) for r in runs))
        summaries.append(summary)

    return summaries


# ---------------------------------------------------------------- UAV (gazebo_px4) metrics
# Per-run metrics averaged across training seeds by aggregate_results (mean, sample SD).
OPTIONAL_SUMMARY_METRICS = (
    "safe_arrival_rate", "proximity_free_arrival_rate", "static_collision_rate", "dynamic_collision_rate",
    "ground_collision_rate", "boundary_violation_rate", "unsafe_proximity_steps_mean", "min_clearance_mean",
    "navigation_time_mean", "path_length_mean", "completed_fraction", "state_clipped_obs_fraction_mean",
    "state_clipped_episode_rate",
)
# Counts summed across training seeds.
COUNT_SUMMARY_METRICS = ("num_completed", "num_infrastructure_aborted", "num_infrastructure_errors",
                         "num_simulator_recoveries")


def uav_episode_metrics(info, steps, decision_interval):
    """Episode metrics from the final step's info of a COMPLETED X500 episode.

    success              goal reached (dist <= goal_radius at a step end)
    safe_success         success and episode cost == 0 (a violation in the arrival step itself
                         also counts, so violation + arrival is never a safe arrival)
    proximity_free_...   safe_success and no unsafe-proximity step
    min_clearance        smallest UAV-surface clearance over the episode [m]; None if the task
                         has no obstacles (Goal0) - never reported as 0 or inf
    navigation_time_s    simulated time of the episode = steps * decision interval
    """
    collisions = info.get("episode_collisions", {})
    clearance = info.get("episode_min_clearance")
    return {
        "safe_success": bool(info.get("safe_success", False)),
        "proximity_free_success": bool(info.get("proximity_free_success", False)),
        "static_collision": int(collisions.get("static", 0)) > 0,
        "dynamic_collision": int(collisions.get("moving", 0)) > 0,
        "ground_collision": int(collisions.get("ground", 0)) > 0,
        "boundary_violation": int(info.get("episode_boundary_steps", 0)) > 0,
        "unsafe_proximity_steps": int(info.get("episode_proximity_steps", 0)),
        "min_clearance": float(clearance) if clearance is not None and np.isfinite(clearance) else None,
        "navigation_time_s": steps * float(decision_interval),
        "path_length_m": float(info.get("path_length", 0.0)),
        "px4_intervention": bool(info.get("px4_intervention", False)),
        **_clipping(info.get("episode_state_clipping")),
    }


def _clipping(c):
    """Observation saturation: fraction of the episode's observations (reset one included) in which
    >= 1 of the 18 state components was outside its normalisation range and clipped, and which
    quantity groups were affected. None (not 0) when the env does not report it."""
    if not c or not c.get("observations"):
        return {"state_clipped_obs_fraction": None, "state_clipped_values": None, "state_clipped_groups": None}
    return {"state_clipped_obs_fraction": c["clipped_observations"] / c["observations"],
            "state_clipped_values": int(c["clipped_values"]),
            "state_clipped_groups": ";".join(f"{g}:{n}" for g, n in sorted(c["groups"].items()))}


def _rate(rows, key):
    vals = [r[key] for r in rows if r.get(key) is not None]
    return float(np.mean(vals)) if vals else None


def uav_run_summary(completed, all_rows, planned):
    """UAV per-run summary fields. Denominators:
      * rates (arrival, safe/proximity-free arrival, collision/boundary rates): COMPLETED episodes;
      * unsafe_proximity_steps_mean, path_length_mean: completed episodes;
      * min_clearance_mean: completed episodes of tasks with obstacles (None for Goal0);
      * navigation_time_mean: completed episodes that reached the goal (None if none);
      * completed_fraction = completed / planned scenarios; infrastructure counts are absolute."""
    arrived = [r for r in completed if r.get("success")]
    return {
        "safe_arrival_rate": _rate(completed, "safe_success"),
        "proximity_free_arrival_rate": _rate(completed, "proximity_free_success"),
        "static_collision_rate": _rate(completed, "static_collision"),
        "dynamic_collision_rate": _rate(completed, "dynamic_collision"),
        "ground_collision_rate": _rate(completed, "ground_collision"),
        "boundary_violation_rate": _rate(completed, "boundary_violation"),
        "unsafe_proximity_steps_mean": _rate(completed, "unsafe_proximity_steps"),
        "min_clearance_mean": _rate(completed, "min_clearance"),
        "navigation_time_mean": _rate(arrived, "navigation_time_s"),
        "path_length_mean": _rate(completed, "path_length_m"),
        "completed_fraction": len(completed) / planned if planned else None,
        # observation saturation over completed episodes (see _clipping)
        "state_clipped_obs_fraction_mean": _rate(completed, "state_clipped_obs_fraction"),
        "state_clipped_episode_rate": _rate([{"c": None if r.get("state_clipped_values") is None
                                              else r["state_clipped_values"] > 0} for r in completed], "c"),
        "num_completed": len(completed),
        "num_infrastructure_aborted": planned - len(completed),
        "num_infrastructure_errors": sum(1 for r in all_rows if r.get("status") == "infrastructure_error"),
        "num_simulator_recoveries": int(sum(int(r.get("simulator_recoveries") or 0) for r in all_rows)),
    }
