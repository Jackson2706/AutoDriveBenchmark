"""PRIVILEGED reference controller for X500Goal1-3 environment validation.

!!! Uses simulator-privileged information: the full scenario (every obstacle and the exact
!!! trajectory of every moving obstacle). Its results show that feasible paths exist and can be
!!! executed by PX4 through the normal action interface. They are NOT a fair baseline against
!!! sensor-based RL / Safe RL agents and must not be reported as such.

Plans once per episode with the conservative space-time planner (src/envs/uav/planner.py), then
tracks the timed path: v = feedforward path velocity + kp * (path position - estimated position).
Tracking is under-damped against PX4's ~0.4 s velocity response (lags then overshoots, peak
deviation up to ~0.8 m, typically 0.1-0.2 m), so it plans with a 0.5 m margin (vs the generator's
0.25 m feasibility margin) and falls back to 0.25 m if the wider plan is infeasible.
Outputs the same normalized 4-D action as an agent; the environment does not assist it.
Not registered in the algorithm factory on purpose (it needs the scenario, which agents never get).
"""
import numpy as np

from src.envs.uav import planner


class PrivilegedPathFollower:
    privileged = True

    def __init__(self, parameter=None):
        p = parameter or {}
        self.kp = float(p.get("kp_horizontal", 2.0))
        self.kp_z = float(p.get("kp_vertical", 0.8))
        self.v_h = float(p.get("max_horizontal_speed", 2.0))
        self.v_v = float(p.get("max_vertical_speed", 1.0))
        self.dt = float(p.get("decision_interval", 0.1))
        # Planning margin used by THIS controller (>= the generator's feasibility margin, for tracking
        # slack); falls back to the generator's margin if the wider plan is infeasible.
        self.plan_margin = p.get("plan_margin", 0.5)   # M4: 0.25 m left 15/90 contacts from tracking lag
        self.path = None
        self.max_deviation = 0.0

    def reset(self, scenario, arena_size, horizon_s):
        """`scenario` = info["scenario"] from env.reset (privileged)."""
        fz = scenario.get("feasibility", {}).get("planner", {})
        margins = ([float(self.plan_margin)] if self.plan_margin is not None else []) + [fz.get("margin", 0.25)]
        for m in margins:
            res = planner.plan(scenario["start"], scenario["goal"], scenario["static_obstacles"],
                               scenario["moving_obstacles"], arena_size, horizon_s,
                               uav_radius=fz.get("uav_radius", 0.4), margin=m,
                               res=fz.get("res", 0.25), dt=fz.get("dt", 0.25))
            if res["feasible"]:
                break
        self.plan_info = {k: res[k] for k in ("feasible", "reason")} | {"arrival_s": res.get("arrival_s"), "margin": m}
        self.max_deviation = 0.0
        if res["feasible"]:
            arr = np.array(res["path"])
            self.t, self.xy = arr[:, 0], arr[:, 1:3]
        else:
            self.t = np.array([0.0])
            self.xy = np.array([scenario["goal"][:2]])       # degrade to straight goal seeking
        self.k = 0
        return self.plan_info

    def _at(self, tau):
        return np.array([np.interp(tau, self.t, self.xy[:, 0]), np.interp(tau, self.t, self.xy[:, 1])])

    def predict(self, observation):
        o = np.asarray(observation, dtype=np.float64)
        tau = self.k * self.dt
        self.k += 1
        target = self._at(tau + self.dt)
        self.max_deviation = max(self.max_deviation, float(np.linalg.norm(self._at(tau) - o[0:2])))
        v = (target - self._at(tau)) / self.dt + self.kp * (target - o[0:2])
        n = np.linalg.norm(v)
        if n > self.v_h:
            v *= self.v_h / n
        vz = float(np.clip(self.kp_z * o[15], -self.v_v, self.v_v))     # o[13:16] = goal - position
        return np.array([v[0] / self.v_h, v[1] / self.v_h, vz / self.v_v, 0.0], dtype=np.float32)
