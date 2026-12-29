"""Proportional go-to-goal reference controller for X500 navigation (validation only).

Uses only the agent observation (estimated state + relative goal) and outputs the same normalized
4-D action as a learning agent. Accepts the M3/M4 prototype observation (16-D, raw relative goal at
13:16) and the official tracks (normalised 18-D state first, Dict "state" for camera/multimodal;
relative goal at 15:18, de-normalised with the task's arena_size and flight_ceiling). It knows nothing about
obstacles; it exists to validate the environment (reachability, horizon), not as a baseline.
"""
import numpy as np


class GoalSeeking:
    REL_GOAL = slice(13, 16)          # prototype observation
    REL_GOAL_OFFICIAL = slice(15, 18)  # official state (src/envs/uav/observations.py)

    def __init__(self, parameter):
        self.kp_xy = float(parameter.get("kp_horizontal", 0.8))
        self.kp_z = float(parameter.get("kp_vertical", 0.8))
        self.v_h = float(parameter.get("max_horizontal_speed", 2.0))   # must match the env limits
        self.v_v = float(parameter.get("max_vertical_speed", 1.0))
        L = [float(v) for v in parameter.get("arena_size", [30.0, 30.0])]
        c = float(parameter.get("flight_ceiling", 6.0))
        self.goal_lo = np.array([-L[0], -L[1], -c])
        self.goal_hi = -self.goal_lo

    def relative_goal(self, observation):
        if isinstance(observation, dict):
            observation = observation["state"]
        obs = np.asarray(observation, dtype=np.float64)
        if obs.shape[0] == 16:
            return obs[self.REL_GOAL]
        return self.goal_lo + obs[self.REL_GOAL_OFFICIAL] * (self.goal_hi - self.goal_lo)

    def predict(self, observation):
        rel = self.relative_goal(observation)
        vh = self.kp_xy * rel[:2]
        n = np.linalg.norm(vh)
        if n > self.v_h:
            vh *= self.v_h / n
        vz = float(np.clip(self.kp_z * rel[2], -self.v_v, self.v_v))
        return np.array([vh[0] / self.v_h, vh[1] / self.v_h, vz / self.v_v, 0.0], dtype=np.float32)
