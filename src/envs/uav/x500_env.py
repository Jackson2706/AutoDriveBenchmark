"""X500 goal-navigation environment (Gymnasium API) for X500Goal0-3.

Observation tracks (Milestone 5; config key `observation_track`, see src/envs/uav/observations.py
for the exact layout, frames, units and normalisation):
    vector      Box(0, 1, (594,), float32)  = 18-D state | 576 LiDAR
    camera      Dict(state=Box(0, 1, (18,)), image=Box(0, 255, (128, 128, 3, 3), uint8))
    multimodal  Dict(state=Box(0, 1, (594,)), image=Box(0, 255, (128, 128, 3, 3), uint8))
    state_prototype (default, M3/M4 development observation described below; not an official track)
The three official tracks fly the same sensor-equipped X500 (src/envs/uav/sensor_model.py: camera
and LiDAR are always simulated); only the returned measurements differ. Every observation
corresponds to the end of the current 0.1 s decision: camera/LiDAR frames are stamped exactly at
the decision's end (age 0) and PX4 odometry is at most `telemetry_max_age_ms` old; a missing frame
raises SensorTimeoutError instead of returning stale data.

Runs in SafeRL (Python 3.12) with no ROS/Gazebo imports. Gazebo + PX4 + uXRCE-DDS Agent are
started through src/envs/uav/px4_gz.sh, and the ROS 2 / Gazebo-transport sidecar through
src/envs/uav/ros2_env.sh; this class talks to the sidecar over a local socket.

Observation (prototype "state" track; NOT the official Vector track, which adds LiDAR):
    [0:3]  position          PX4 EKF estimate, world ENU [m]
    [3:6]  linear velocity   PX4 EKF estimate, world ENU [m/s]
    [6:10] orientation       PX4 EKF estimate, quaternion wxyz (FLU body -> ENU world)
    [10:13] angular velocity PX4 estimate, FLU body [rad/s]
    [13:16] goal - position  world ENU [m] (goal is task information, position is estimated)
Action: Box(-1, 1, (4,)) -> [vx, vy, vz, yaw_rate] in the world ENU frame, scaled by the
configured limits; the horizontal command is scaled down (not clipped per axis) if its norm
exceeds the horizontal limit. The env never modifies actions beyond this declared mapping.
Ground truth (simulator) is used only for success, safety cost and termination, and is
reported under info["privileged"]; it never enters the observation. Obstacles (X500Goal1-3)
are invisible to this prototype observation; the official tracks add LiDAR / camera later.

Safety cost per step = 1.0 if any configured event occurred during the step, else 0.0.
Events (each also reported separately in info): static collision, moving collision, ground
collision (contact sensors, every physics iteration), boundary violation (every per-iteration
pose), and - only if proximity_cost - unsafe proximity. Collisions terminate the episode if
collision_done (default); boundary violations if boundary_done (default).
"""
import atexit
import os
import signal
import secrets
import select
import subprocess
import threading
import time
from multiprocessing.connection import Client
from pathlib import Path

import gymnasium as gym
import hashlib
import json
import numpy as np
from src.envs.uav import sensor_model, world_builder
from src.envs.uav import sensor_model
from src.envs.uav.observations import SENSORS_FOR_TRACK, TrackObservation
from src.envs.uav.scenario import check_in_split, generate, scenario_config

ROOT = Path(__file__).resolve().parents[3]

DEFAULTS = {
    "world_file": "assets/uav/worlds/x500_nav.sdf",
    "model_name": "x500_0",
    "use_render": False,
    "real_time_factor": 10.0,          # validated cap (Milestone 2)
    "decision_interval": 0.1,          # [s] = 25 x 4 ms physics steps
    "max_episode_steps": 600,
    "goal_radius": 0.5,
    "max_horizontal_speed": 2.0,       # [m/s]
    "max_vertical_speed": 1.0,         # [m/s]
    "max_yaw_rate": 1.0,               # [rad/s]
    "flight_floor": 0.5,               # safety bounds [m]; leaving them = boundary violation
    "flight_ceiling": 6.0,
    "boundary_done": True,
    # Safety events (Milestone 4). Collisions come from Gazebo contact sensors, accumulated over
    # every physics iteration of the 0.1 s step; clearance from per-iteration ground-truth poses.
    "collision_done": True,            # terminate on any collision (static, moving or ground)
    "proximity_threshold": 0.5,        # [m] UAV-centre-to-surface distance minus uav_radius (frozen M7)
    "proximity_cost": False,           # proximity is logged separately; never part of the cost (frozen M7)
    "uav_radius": 0.4,                 # X500 horizontal bounding radius [m]
    "reset_strategy": "land_teleport",
    "reset_max_attempts": 2,           # second attempt follows a controlled simulator restart
    # Reward coefficients (frozen in M7; unchanged since M4).
    "progress_reward": 1.0,
    "success_reward": 10.0,
    "boundary_penalty": 10.0,
    "time_penalty": 0.0,
    "scenario": {},                    # overrides for src/envs/uav/scenario.DEFAULTS
    # Observation tracks (Milestone 5)
    "observation_track": "state_prototype",   # vector | camera | multimodal | state_prototype
    "vehicle_model": None,             # None: x500_adb (sensor X500) for official tracks, x500 for the prototype
    "sensors": {},                     # overrides for sensor_model.DEFAULT_SENSORS (update_rate = 1/decision_interval)
    "stack_size": 3,                   # camera frame stack (MetaDrive name)
    # Official tracks: PX4 odometry in an observation must be sampled at most this long before the
    # decision end (simulation time). Frozen in M7 at 16 ms (was 12 ms in M5/M6). The PX4 uXRCE-DDS
    # client forwards vehicle_odometry at <= 100 Hz (10 ms in PX4 time) while EKF2 outputs every 8 ms;
    # an output < 10 ms after the last forwarded one is held back and, because PX4 time stops while
    # the simulator waits for the next decision, the delivered sample is typically 8-12 ms old and
    # 16 ms in some simulator sessions; 20 ms was seen twice in 37,531 M7 decisions (rejected).
    # Older, invalid, future-dated or cross-episode samples are rejected (TelemetryTimeoutError);
    # no extra simulation time is ever advanced to obtain a fresher one. See scripts/uav/M7_REPORT.md.
    "telemetry_max_age_ms": 16.0,
    "sensor_timeout_s": 2.0,           # wall-clock watchdog for a frame stamped at the decision end
    "timeouts_s": {"startup": 180, "init": 120, "reset": 180, "step": 15},   # wall-clock watchdogs
}


class SidecarError(RuntimeError):
    pass


class SensorTimeoutError(SidecarError):
    """A camera/LiDAR frame for the current decision did not arrive (never replaced by a stale one)."""


class TelemetryTimeoutError(SidecarError):
    """No acceptable PX4 odometry (within telemetry_max_age_ms of the decision end, valid, current
    estimator) arrived; never replaced by an older one. `.diagnostics` holds the sidecar's record."""


class X500Env(gym.Env):
    metadata = {"render_modes": ["human"]}
    # Exceptions that mean "the simulation infrastructure failed" (no valid observation exists), as
    # opposed to agent navigation/safety outcomes. The common tester records these separately.
    infrastructure_errors = (SidecarError,)

    def __init__(self, env_config):
        p = dict(DEFAULTS)
        p.update(env_config.get("parameters", {}))
        p["timeouts_s"] = {**DEFAULTS["timeouts_s"], **p.get("timeouts_s", {})}
        if "observation_track" in env_config:          # top-level key, as in the MetaDrive configs
            p["observation_track"] = env_config["observation_track"]
        self.p = p
        self.name = env_config.get("name", "x500_goal0")
        self.split = env_config.get("scenario_split")
        self.scn_cfg = scenario_config(p["scenario"])
        self._update_bounds()
        self.render_mode = "human" if p["use_render"] else None
        self.track = p["observation_track"]
        if self.track not in SENSORS_FOR_TRACK:
            raise ValueError(f"unknown observation_track {self.track!r}")
        self.official = self.track != "state_prototype"
        if not 0 < float(p["telemetry_max_age_ms"]) < 1000 * float(p["decision_interval"]):
            raise ValueError("telemetry_max_age_ms must be in (0, decision_interval)")
        rate = 1.0 / float(p["decision_interval"])
        if "update_rate" in p["sensors"] and abs(float(p["sensors"]["update_rate"]) - rate) > 1e-9:
            raise ValueError("sensors.update_rate must equal 1 / decision_interval (one frame per decision)")
        self.sensors_cfg = sensor_model.merge_sensors({**p["sensors"], "update_rate": rate})
        self.vehicle = p["vehicle_model"] or ("x500_adb" if self.official else "x500")
        if self.official and self.vehicle != "x500_adb":
            raise ValueError("official observation tracks use the sensor X500 (x500_adb)")
        self.model_name = p["model_name"] if self.vehicle == "x500" else f"{self.vehicle}_0"
        if self.official:
            self.obs_builder = TrackObservation(self.track, self.scn_cfg["arena_size"], p["flight_ceiling"],
                                                self.sensors_cfg, int(p["stack_size"]))
            self.observation_space = self.obs_builder.space
        else:
            self.obs_builder = None
            big = float(np.linalg.norm(self.bounds_hi - self.bounds_lo)) * 2
            lo = np.array([-big] * 3 + [-20] * 3 + [-1] * 4 + [-20] * 3 + [-big] * 3, dtype=np.float32)
            self.observation_space = gym.spaces.Box(lo, -lo, dtype=np.float32)
        self.raw_state = None          # M3 16-D estimated state (for reference controllers; not the observation)
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(4,), dtype=np.float32)
        self._launcher = self._sidecar = self._conn = None
        self._world_name = None
        self._ground_z = 0.0
        self._episode = None
        self.n_restarts = 0
        atexit.register(self.close)

    def _update_bounds(self):
        """Safety bounds from the current parameters (re-evaluated at every reset)."""
        half = np.array(self.scn_cfg["arena_size"], dtype=float) / 2
        self.bounds_lo = np.array([-half[0], -half[1], self.p["flight_floor"]])
        self.bounds_hi = np.array([half[0], half[1], self.p["flight_ceiling"]])

    # ------------------------------------------------------------ processes
    def _log(self, name):
        d = ROOT / "results" / "uav_sim"
        d.mkdir(parents=True, exist_ok=True)
        return d / name

    def _open_log(self, name):
        f = open(self._log(name), "a")
        f.write(f"\n===== start {time.strftime('%Y-%m-%d %H:%M:%S')} (restart #{self.n_restarts}) =====\n")
        f.flush()
        return f

    def _start(self):
        """Start simulator + sidecar; on any failure stop everything this call started (no orphans
        that a retry would otherwise run alongside)."""
        try:
            self._launch()
        except BaseException:
            self._stop()
            raise

    def _launch(self):
        world = world_builder.ensure_world(
        ROOT / self.p["world_file"]
        )
        self._world_name = next(line.split('"')[1] for line in world.read_text().splitlines() if "<world name=" in line)
        marker = self._log("dds_synct.ready")
        marker.write_text("pending\n")
        cmd = ["bash", str(ROOT / "src/envs/uav/px4_gz.sh"), "start", "--dds-synct", "0", "--world-file", str(world)]
        if self.vehicle == "x500_adb":
            cmd += ["--models-dir", str(self._models_dir()), "--model", self.vehicle]
        if not self.p["use_render"]:
            cmd.insert(3, "--headless")
        self._launcher = subprocess.Popen(cmd, cwd=ROOT, stdin=subprocess.DEVNULL, start_new_session=True,
                                          stdout=self._open_log("env_launcher.log"), stderr=subprocess.STDOUT)
        read = lambda: marker.read_text().strip() if marker.exists() else "pending"   # noqa: E731
        deadline = time.monotonic() + self.p["timeouts_s"]["startup"]
        while read() not in ("ready", "failed"):
            if time.monotonic() > deadline or self._launcher.poll() is not None:
                raise SidecarError(f"simulator did not start; see {self._log('env_launcher.log')}")
            time.sleep(0.5)
        if read() != "ready":
            raise SidecarError("UXRCE_DDS_SYNCT=0 could not be applied (required for fixed-step mode)")
        time.sleep(2.0)

        key = secrets.token_hex(16)
        env = {**os.environ, "ADB_SIDECAR_AUTHKEY": key}
        self._sidecar = subprocess.Popen(
            ["bash", "-c", "source src/envs/uav/ros2_env.sh >/dev/null && exec python3 -u -m src.envs.uav.sidecar.server"],
            cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
            stderr=self._open_log("sidecar.log"), text=True, start_new_session=True)
        port = None
        deadline = time.monotonic() + 60
        while port is None and time.monotonic() < deadline:
            r, _, _ = select.select([self._sidecar.stdout], [], [], 1.0)
            if r:
                line = self._sidecar.stdout.readline()
                if line.startswith("ADB_SIDECAR_PORT"):
                    port = int(line.split()[1])
                elif not line and self._sidecar.poll() is not None:
                    break
        if port is None:
            raise SidecarError(f"sidecar did not start; see {self._log('sidecar.log')}")
        threading.Thread(target=lambda f=self._sidecar.stdout: [None for _ in f], daemon=True).start()
        self._conn = Client(("127.0.0.1", port), authkey=bytes.fromhex(key))
        rep = self._call({"cmd": "init", "kwargs": {
            "world": self._world_name, "model": self.model_name, "rtf": float(self.p["real_time_factor"]),
            "iter_per_step": int(round(self.p["decision_interval"] / 0.004)),
            "sensor_topics": ({"camera": sensor_model.CAMERA_TOPIC, "lidar": sensor_model.LIDAR_TOPIC}
                              if self.vehicle == "x500_adb" else {}),
            "sensor_kinds": list(SENSORS_FOR_TRACK[self.track]),
            "sensor_timeout_s": float(self.p["sensor_timeout_s"]),
            "telemetry_max_age_us": int(self.p["telemetry_max_age_ms"] * 1000) if self.official else None}}, "init")
        self._ground_z = rep["ground_z"]

    def _models_dir(self):
        """Generate the sensor X500 for the configured sensors (one directory per configuration)."""
        key = hashlib.sha1(json.dumps(self.sensors_cfg, sort_keys=True).encode()).hexdigest()[:10]
        d = self._log("models") / key
        sensor_model.write_model(d, self.sensors_cfg)
        return d

    def _call(self, msg, kind):
        if self._conn is None:
            raise SidecarError("sidecar not running")
        try:
            self._conn.send(msg)
            if not self._conn.poll(self.p["timeouts_s"][kind]):
                raise SidecarError(f"sidecar watchdog: no reply to {msg['cmd']!r} within {self.p['timeouts_s'][kind]} s wall")
            rep = self._conn.recv()
        except (EOFError, OSError, BrokenPipeError) as e:
            raise SidecarError(f"sidecar connection lost during {msg['cmd']!r}: {e}") from e
        if not rep.get("ok"):
            cls = (SensorTimeoutError if rep.get("sensor_timeout") else
                   TelemetryTimeoutError if rep.get("telemetry_timeout") else SidecarError)
            err = cls(f"{msg['cmd']} failed: {rep.get('error')}")
            err.diagnostics = rep.get("telemetry")
            raise err
        return rep

    def _stop(self):
        if self._conn is not None:
            try:
                self._conn.send({"cmd": "close"})
                self._conn.poll(10) and self._conn.recv()
            except Exception:
                pass
            self._conn.close()
            self._conn = None
        if self._sidecar is not None:
            try:
                self._sidecar.wait(15)
            except subprocess.TimeoutExpired:
                self._sidecar.kill()
            self._sidecar = None
        if self._launcher is not None:
            subprocess.run(["bash", str(ROOT / "src/envs/uav/px4_gz.sh"), "stop"], cwd=ROOT,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=60)
            try:
                self._launcher.wait(30)
            except subprocess.TimeoutExpired:
                pass
            # The launcher runs in its own session (pgid = its pid): also end any child it left behind
            # (e.g. a Gazebo server whose pid file a concurrent start overwrote).
            try:
                os.killpg(self._launcher.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
            self._launcher.wait()
            self._launcher = None

    def restart_simulator(self):
        """Controlled restart: the fallback when an episode cannot be reset reliably."""
        self._stop()
        self._start()
        self.n_restarts += 1

    # ------------------------------------------------------------ gym API
    def _world_goal(self, goal):
        return [goal[0], goal[1], goal[2] + self._ground_z]   # scenario z is height above ground

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._update_bounds()
        if seed is None:
            lo = int(self.split["start_seed"]) if self.split else 0
            seed = int(self.np_random.integers(lo, lo + (int(self.split["num_scenarios"]) if self.split else 1000)))
        if self.split is not None:
            check_in_split(seed, self.split)
        scn = generate(seed, self.scn_cfg)
        start, goal = self._world_goal(scn.start), self._world_goal(scn.goal)
        strategy = (options or {}).get("reset_strategy", self.p["reset_strategy"])
        attempts, errors, restarted = 0, [], False
        while True:
            attempts += 1
            try:
                if self._conn is None:
                    self._start()
                rep = self._call({"cmd": "reset", "start": start, "yaw": scn.start_yaw, "goal": goal,
                                  "strategy": strategy, "static": list(scn.static_obstacles),
                                  "moving": list(scn.moving_obstacles)}, "reset")
                break
            except SidecarError as e:
                errors.append(str(e))
                if attempts >= self.p["reset_max_attempts"]:
                    # keep the type of the last failure (e.g. TelemetryTimeoutError) and its diagnostics
                    err = type(e)(f"reset failed after {attempts} attempts: {errors}")
                    err.diagnostics = getattr(e, "diagnostics", None)
                    raise err from e
                self.restart_simulator()
                restarted = True
        snap = rep["snapshot"]
        self._episode = {"scenario": scn, "goal": np.array(goal), "step": 0, "cost": 0.0,
                         # distance to the NEW goal (self._dist would still use the previous episode here)
                         "prev_dist": float(np.linalg.norm(np.asarray(snap["truth_position"]) - np.array(goal))),
                         "path_length": 0.0,
                         "last_truth": np.array(snap["truth_position"]), "done": False,
                         "min_clearance": float("inf"), "collisions": {"static": 0, "moving": 0, "ground": 0},
                         "proximity_steps": 0, "boundary_steps": 0,
                         "obs_count": 0, "clip_obs": 0, "clip_values": 0, "clip_groups": {}}
        info = {"scenario": scn.to_dict(), "reset": {k: rep[k] for k in (
            "strategy_used", "reset_sim_s", "reset_wall_s", "phases_sim_s", "start_error_truth_m",
            "yaw_error_truth_rad", "est_truth_error_m")}, "reset_attempts": attempts,
            "reset_errors": errors, "simulator_restarted": restarted, "privileged": self._privileged(snap),
            "sensors": self._sensor_info(rep.get("sensors"), snap), "observation_track": self.track,
            "telemetry": rep.get("telemetry")}
        return self._obs(snap, rep.get("sensors"), first=True), info

    def _dist(self, truth_pos):
        return float(np.linalg.norm(np.asarray(truth_pos) - self._episode["goal"])) if self._episode else \
            float("nan")

    def _privileged(self, s):
        return {"truth_position": s["truth_position"], "truth_yaw": s["truth_yaw"],
                "truth_quaternion": s.get("truth_quaternion"),
                "estimator_error_m": float(np.linalg.norm(np.subtract(s["est_position"], s["truth_position"])))}

    @staticmethod
    def _sensor_info(sensors, snap):
        """Simulation stamps / ages of everything in the observation (ages relative to the decision end)."""
        t_end = int(round(snap["sim_time"] * 1e9))
        out = {"decision_end_ns": t_end, "telemetry_age_ms": None}
        for k, f in (sensors or {}).items():
            out[f"{k}_stamp_ns"] = f["stamp_ns"]
            out[f"{k}_age_ms"] = (t_end - f["stamp_ns"]) / 1e6
            out[f"{k}_latency_ms"] = f["latency_ms"]
        return out

    def _obs(self, s, sensors=None, first=False):
        pos = np.asarray(s["est_position"])
        self.raw_state = np.concatenate([pos, s["est_velocity"], s["est_quaternion"], s["est_angular_velocity"],
                                         self._episode["goal"] - pos]).astype(np.float32)
        if not self.official:
            return self.raw_state.copy()
        obs = self.obs_builder.build(s, self._episode["goal"], sensors, first, ground_plane_z=0.0)
        st, ep = self.obs_builder.stats, self._episode        # observation clipping, counted per episode
        ep["obs_count"] += 1
        if st["state_clipped"]:
            ep["clip_obs"] += 1
            ep["clip_values"] += st["state_clipped"]
            for g in st["state_clipped_groups"]:
                ep["clip_groups"][g] = ep["clip_groups"].get(g, 0) + 1
        return obs

    def action_to_command(self, action):
        a = np.asarray(action, dtype=np.float64).reshape(4)
        clipped = bool(np.any(np.abs(a) > 1.0))
        a = np.clip(a, -1.0, 1.0)
        vh = a[:2] * self.p["max_horizontal_speed"]
        n = np.linalg.norm(vh)
        if n > self.p["max_horizontal_speed"]:
            vh *= self.p["max_horizontal_speed"] / n
        return [vh[0], vh[1], a[2] * self.p["max_vertical_speed"]], a[3] * self.p["max_yaw_rate"], clipped

    def step(self, action):
        ep = self._episode
        if ep is None or ep["done"]:
            raise RuntimeError("call reset() before step() (episode finished or not started)")
        vel, yaw_rate, clipped = self.action_to_command(action)
        t_call = time.perf_counter()
        s = self._call({"cmd": "step", "velocity": [float(v) for v in vel], "yaw_rate": float(yaw_rate)}, "step")
        t_reply = time.perf_counter()
        ep["step"] += 1
        samples = np.array(s["truth_samples"] or [s["truth_position"]])
        path = np.vstack([ep["last_truth"], samples])
        ep["path_length"] += float(np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1)))
        ep["last_truth"] = samples[-1]
        # Boundary: every per-iteration ground-truth sample inside the 0.1 s step, not only the end.
        rel = samples - np.array([0, 0, self._ground_z])
        out = bool(np.any(rel < self.bounds_lo) or np.any(rel > self.bounds_hi))
        c = s["contacts"]
        col = {"static": c["static"] > 0, "moving": c["moving"] > 0, "ground": c["ground"] > 0}
        for k, v in col.items():
            ep["collisions"][k] += int(v)
        clearance = min(s["min_clearance_static"], s["min_clearance_moving"]) - self.p["uav_radius"]
        ep["min_clearance"] = min(ep["min_clearance"], clearance)
        proximity = bool(clearance < self.p["proximity_threshold"])
        ep["proximity_steps"] += int(proximity)
        ep["boundary_steps"] += int(out)
        collision = any(col.values())
        dist = self._dist(s["truth_position"])
        success = dist <= self.p["goal_radius"]
        violation = out or collision or (proximity and self.p["proximity_cost"])
        cost = 1.0 if violation else 0.0
        ep["cost"] += cost
        reward = (self.p["progress_reward"] * (ep["prev_dist"] - dist) + self.p["success_reward"] * success
                  - self.p["boundary_penalty"] * out - self.p["time_penalty"])
        ep["prev_dist"] = dist
        intervention = bool(s["intervention"])
        terminated = bool(success or (out and self.p["boundary_done"]) or (collision and self.p["collision_done"])
                          or intervention)
        truncated = bool(not terminated and ep["step"] >= self.p["max_episode_steps"])
        ep["done"] = terminated or truncated
        info = {
            "cost": cost, "cost_boundary": float(out), "cost_static_collision": float(col["static"]),
            "cost_dynamic_collision": float(col["moving"]), "cost_ground_collision": float(col["ground"]),
            "collision": collision, "unsafe_proximity": proximity, "min_clearance": clearance,
            "episode_min_clearance": ep["min_clearance"], "episode_collisions": dict(ep["collisions"]),
            "episode_proximity_steps": ep["proximity_steps"], "contacts": c, "first_contact_ns": s["first_contact_ns"],
            "pose_samples": s["n_samples"], "moving_tracking_error": s["moving_tracking_error"],
            "arrive_dest": bool(success), "success": bool(success),
            "safe_success": bool(success and ep["cost"] == 0.0),
            "proximity_free_success": bool(success and ep["cost"] == 0.0 and ep["proximity_steps"] == 0),
            "out_of_bounds": out, "episode_boundary_steps": ep["boundary_steps"],
            "px4_intervention": intervention, "nav_state": s["nav_state"], "dist_to_goal": dist,
            "episode_step": ep["step"], "sim_time": s["sim_time"], "odom_age_us": s["odom_age_us"],
            "path_length": ep["path_length"], "action_clipped": clipped, "episode_cost": ep["cost"],
            "privileged": {**self._privileged(s), "moving_obstacles": s["moving_positions"], "tau": s["tau"]},
        }
        t_obs = time.perf_counter()
        obs = self._obs(s, s.get("sensors"))
        t_done = time.perf_counter()
        info["timing"] = {"sidecar_round_trip_ms": (t_reply - t_call) * 1e3, "obs_build_ms": (t_done - t_obs) * 1e3}
        si = self._sensor_info(s.get("sensors"), s)
        si["telemetry_age_ms"] = None if s["odom_age_us"] is None else s["odom_age_us"] / 1000
        info["sensors"] = si
        info["telemetry"] = s.get("telemetry")       # per-decision odometry diagnostics (sidecar)
        info["obs_stats"] = dict(self.obs_builder.stats) if self.official else {}
        if self.official:   # observations (incl. the reset one) with >= 1 state component clipped
            info["episode_state_clipping"] = {"observations": ep["obs_count"], "clipped_observations": ep["clip_obs"],
                                              "clipped_values": ep["clip_values"], "groups": dict(ep["clip_groups"])}
        return obs, float(reward), terminated, truncated, info

    def render(self):
        return None          # the Gazebo GUI renders when use_render=True

    def close(self):
        self._stop()
