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

        summaries.append({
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
        })

    return summaries
