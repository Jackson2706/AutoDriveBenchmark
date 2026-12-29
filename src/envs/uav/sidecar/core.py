"""Simulator core of the UAV sidecar (runs in the ROS 2 Python, never in SafeRL).

One decision = exactly `iter_per_step` Gazebo iterations (25 x 4 ms = 0.1 s) while the
world is paused. Rules learned in Milestone 2 are enforced here:
  * GCS heartbeat every decision (sim time); PX4 requires a GCS link to arm.
  * Offboard setpoints are published only while PX4 is in OFFBOARD (or while entering it).
  * Every decision waits for PX4 odometry sampled within the step and drains all callbacks.
  * The UAV is teleported only when disarmed and landed.
Frames: benchmark world = Gazebo ENU world. PX4 local NED is mapped through `origin`
(Gazebo position of the PX4 local origin, measured at start-up).

Sensor synchronisation (Milestone 5). Gazebo renders a sensor with update_rate 1/dt at simulation
times that are exact multiples of dt (measured in M5: frames stamped k * 0.1 s). M2's "frames one
step old" came from decision boundaries lying 52-96 ms past those render instants. At start-up the
decision boundary is aligned once to a multiple of dt (a few 4 ms iterations, before any episode),
after which every decision of exactly 25 iterations ends on a render instant; each agent step then
waits (wall-clock watchdog only) for frames stamped EXACTLY at the step's end time. A missing frame
raises SensorTimeout; an older or duplicated frame is never returned.
"""
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import rclpy

from src.envs.uav import frames
from src.envs.uav import obstacles as O
from src.envs.uav.sidecar.gz_link import GzLink
from src.envs.uav.sidecar.px4_link import Px4Link

OFFBOARD = 14
MAX_RTF = 10.0          # Milestone 2: higher factors altered PX4 closed-loop dynamics


PX4_BIN = Path(os.environ.get("PX4_DIR", Path(__file__).resolve().parents[4] / "dependencies/PX4-Autopilot")) \
    / "build/px4_sitl_default/bin"


class SimError(RuntimeError):
    """The simulator could not do what was asked (caller may restart it)."""


class SensorTimeout(SimError):
    """A required camera/LiDAR frame for the current decision did not arrive in time."""


class TelemetryTimeout(SimError):
    """No acceptable PX4 odometry (fresh within the required age of the decision end, valid, not
    future-dated, from the current estimator) arrived in time. The sim is paused, so a missing message
    cannot be replaced; an older estimate is never substituted. `diag` = telemetry_diag() record."""

    def __init__(self, msg, diag=None):
        super().__init__(msg)
        self.diag = diag


def yaw_quat(yaw):
    return np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])


class SimCore:
    def __init__(self, world, model="x500_0", rtf=10.0, iter_per_step=25, step_ns=4_000_000,
                 telemetry_timeout_s=60.0, sensor_topics=None, sensor_kinds=(), sensor_timeout_s=2.0,
                 telemetry_max_age_us=None):
        if rtf > MAX_RTF:
            raise ValueError(f"real-time factor {rtf} exceeds validated cap {MAX_RTF}")
        self.iter_per_step, self.step_ns = iter_per_step, step_ns
        self.dt = iter_per_step * step_ns * 1e-9
        rclpy.init()
        self.node = rclpy.create_node("adb_uav_sidecar")
        self.px4 = Px4Link(self.node, stamp_mode="zero")    # PX4 stamps commands on receipt (sim time)
        self.gz = GzLink(world=world, model=model)
        self.model = model
        self.sensor_topics = dict(sensor_topics or {})
        self.sensor_kinds = [k for k in sensor_kinds if k in self.sensor_topics]   # returned to the env
        self.sensor_timeout_s = float(sensor_timeout_s)
        self.telemetry_max_age_us = telemetry_max_age_us   # None: M3/M4 behaviour (25 ms)
        self.sensor_stats = {"timeouts": 0, "frames": 0, "telemetry_timeouts": 0}
        self.odom_min_us = 0          # odometry sampled before this (previous estimator instance) is rejected
        try:
            self._init_sim(rtf, telemetry_timeout_s)
        except BaseException:
            self.close()      # release gz subscriptions (a callback during interpreter exit aborts)
            raise

    def _init_sim(self, rtf, telemetry_timeout_s):
        deadline = time.monotonic() + telemetry_timeout_s
        while time.monotonic() < deadline:
            rclpy.spin_once(self.node, timeout_sec=0.05)
            if all(k in self.px4.latest for k in ("odometry", "status", "land_detected", "local_position")) \
                    and self.gz.ground_truth() is not None and self.gz.sim_time_ns() is not None:
                break
        else:
            raise SimError(f"no telemetry: px4 counts={self.px4.counts}, gz pose={self.gz.ground_truth() is not None}")
        if not self.gz.set_real_time_factor(rtf):
            raise SimError("set_physics rejected")
        if not self.gz.pause():
            raise SimError("pause rejected")
        if not self.gz.attach_uav_pose_publisher():
            raise SimError("could not attach the per-iteration UAV pose publisher")
        if self.sensor_topics:
            self.gz.enable_sensors(self.sensor_topics)
        self.align_decision_phase()
        self.drain()
        for _ in range(10):                      # settle a few steps, then measure the frame offset
            self.tick()
        n = len(self.tick()["samples"])
        if n != self.iter_per_step:
            raise SimError(f"expected {self.iter_per_step} UAV pose samples per decision, got {n}")
        st, gt = self.px4.state(), self.gz.ground_truth()
        self.origin = gt[1] - st["position"]     # world position of PX4's local origin
        self.ground_z = float(gt[1][2])
        self.n_ticks = 0
        self.static_obs, self.moving_obs = [], []      # current scenario obstacles (spawned names)
        self.episode_tag = 0
        self.tau0 = None                               # sim time [ns] of the first agent step
        self._last_measured = {}

    # ---------------------------------------------------------------- basics
    @property
    def period_ns(self):
        return self.iter_per_step * self.step_ns

    def _settled_sim_time(self, quiet_s=0.05, max_s=2.0):
        """Sim time once the clock has stopped changing (right after a pause request Gazebo may still
        run an iteration or two, and the clock topic lags the server)."""
        end = time.monotonic() + max_s
        last, since = self.gz.sim_time_ns(), time.monotonic()
        while time.monotonic() < end:
            time.sleep(0.005)
            t = self.gz.sim_time_ns()
            if t != last:
                last, since = t, time.monotonic()
            elif time.monotonic() - since >= quiet_s:
                return t
        raise SimError("simulation clock did not settle while paused")

    def align_decision_phase(self, setpoint=None):
        """Advance < 25 single iterations so that sim time is a multiple of the decision interval.
        Done only outside episodes (start-up; end of a reset if ever needed); the extra sim time is
        part of the start-up/reset time, never of an agent step. Returns the iterations added."""
        added = 0
        for _ in range(3):
            t = self._settled_sim_time()
            n = int((-t % self.period_ns) // self.step_ns)
            if n == 0:
                return added
            self.px4.gcs.send()
            if setpoint is not None and self.offboard():
                setpoint()
            self.gz.step(n)
            added += n
        t = self._settled_sim_time()
        if t % self.period_ns:
            raise SimError(f"could not align the decision boundary (sim {t} ns)")
        return added

    def drain(self, quiet_s=0.004, max_s=1.0):
        end = time.monotonic() + max_s
        last_total, last_change = -1, time.monotonic()
        while time.monotonic() < end:
            rclpy.spin_once(self.node, timeout_sec=0.0005)
            total = sum(self.px4.counts.values())
            if total != last_total:
                last_total, last_change = total, time.monotonic()
            elif time.monotonic() - last_change > quiet_s:
                return

    def offboard(self):
        return self.px4.nav_state() == OFFBOARD

    def tick(self, setpoint=None, force=False, require_odom=True, require_sensors=False, max_odom_age_us=25_000):
        """Advance one decision (0.1 s sim). `setpoint` is a callable publishing a PX4
        setpoint; it is sent only in OFFBOARD unless `force` (used to enter OFFBOARD).
        With require_sensors, also wait for the configured camera/LiDAR frames stamped exactly at
        the new sim time (SensorTimeout otherwise)."""
        self.px4.gcs.send()
        if setpoint is not None and (force or self.offboard()):
            setpoint()
        self.drain()
        self.gz.pop_samples()
        sim0 = self.gz.sim_time_ns()
        if self.sensor_topics:
            self.gz.prune_frames(sim0 + 1)              # nothing from before this decision survives
        self.px4.odom_log.clear()
        ooo0 = self.px4.odom_out_of_order
        sim1 = self.gz.step(self.iter_per_step)
        t_sim_done = time.monotonic()
        target_us = sim1 // 1000
        deadline = time.monotonic() + (2.0 if require_odom else 0.05)
        problem = "no odometry"
        while time.monotonic() < deadline:
            rclpy.spin_once(self.node, timeout_sec=0.002)
            problem = self.odom_problem(target_us, max_odom_age_us)
            if problem is None:
                break
        wait_ms = (time.monotonic() - t_sim_done) * 1e3
        if problem is not None:
            self._telemetry_fail(sim1, target_us, wait_ms, ooo0, problem, max_odom_age_us, require_odom)
        frames_ = None
        if require_sensors and self.sensor_kinds:
            if sim1 % self.period_ns:
                raise SimError(f"decision boundary {sim1} ns is not on a sensor render instant")
            try:
                frames_ = self.gz.wait_frames(self.sensor_kinds, sim1, self.sensor_timeout_s)
            except TimeoutError as e:
                self.sensor_stats["timeouts"] += 1
                raise SensorTimeout(str(e)) from None
            self.sensor_stats["frames"] += 1
        self.drain()
        if problem is None:      # after the final drain: the NEWEST odometry PX4 delivered for this step
            problem = self.odom_problem(target_us, max_odom_age_us)
            if problem is not None:
                self._telemetry_fail(sim1, target_us, wait_ms, ooo0, problem, max_odom_age_us, require_odom)
        telem = self.telemetry_diag(target_us, wait_ms, ooo0, problem)
        self._prev_target_us = target_us
        odom_us = None if problem is not None else target_us - telem["age_us"]
        self.n_ticks = getattr(self, "n_ticks", 0) + 1
        return {"sim_ns": sim1, "odom_age_us": None if odom_us is None else target_us - odom_us,
                "samples": self.gz.pop_samples(), "frames": frames_, "t_sim_done": t_sim_done, "telemetry": telem}

    def _telemetry_fail(self, sim1, target_us, wait_ms, ooo0, problem, max_age_us, require_odom, where="after step"):
        if not require_odom:
            return
        telem = self.telemetry_diag(target_us, wait_ms, ooo0, problem)
        self._prev_target_us = target_us
        self.sensor_stats["telemetry_timeouts"] += 1
        seen = "none" if telem["age_us"] is None else f"{telem['age_us'] / 1000:.1f} ms"
        raise TelemetryTimeout(f"PX4 telemetry rejected {where} at sim {sim1 / 1e9:.3f}s: {problem} "
                               f"(required age <= {max_age_us / 1000:g} ms; newest odometry age {seen})", telem)

    def odom_problem(self, target_us, max_age_us):
        """Why the newest PX4 odometry is not acceptable for a decision ending at target_us (None = OK).
        Rejects missing, invalid (zero stamp, non-finite values), future-dated, cross-episode (sampled
        before the current estimator instance started) and stale (older than max_age_us) telemetry."""
        o = self.px4.latest.get("odometry")
        if o is None:
            return "no odometry"
        ts = int(o.timestamp_sample)
        if ts <= 0:
            return "invalid timestamp"
        if ts > target_us:
            return f"future-dated sample ({(ts - target_us) / 1000:.1f} ms after the decision end)"
        if ts < self.odom_min_us:
            return "cross-episode sample (before the estimator restart)"
        if target_us - ts > max_age_us:
            return "stale"
        if not (np.all(np.isfinite(o.position)) and np.all(np.isfinite(o.q)) and np.all(np.isfinite(o.velocity))
                and np.all(np.isfinite(o.angular_velocity))):
            return "invalid (non-finite) estimate"
        return None

    def telemetry_diag(self, target_us, wait_ms, ooo0, problem):
        """Per-decision telemetry record, for accepted AND rejected decisions (all ages in us, relative
        to the decision end). `held_over` counts odometry samples received during this step that were
        produced before the PREVIOUS decision end (PX4 delayed them past that pause)."""
        o = self.px4.latest.get("odometry")
        age = None if o is None else target_us - int(o.timestamp_sample)
        log = list(self.px4.odom_log)
        prev = getattr(self, "_prev_target_us", None)

        def age_of(key):
            m = self.px4.latest.get(key)
            return None if m is None else target_us - int(m.timestamp_sample)
        return {"age_us": age, "problem": problem, "n_received": len(log),
                "newest_received_age_us": None if not log else target_us - max(log),
                "received_ages_us": sorted(target_us - t for t in log),
                "held_over": 0 if prev is None else sum(1 for t in log if t <= prev),
                "out_of_order": self.px4.odom_out_of_order - ooo0,
                "attitude_age_us": age_of("attitude"), "local_position_age_us": age_of("local_position"),
                "wait_ms": round(wait_ms, 3)}

    def sensor_reply(self, frames_, sim_ns, t_sim_done):
        """Pack frames for the env: raw bytes + simulation stamps, ages and wall latencies."""
        out = {}
        for k, f in (frames_ or {}).items():
            out[k] = {kk: vv for kk, vv in f.items() if kk != "arrival"}
            out[k].update(stamp_ns=sim_ns, age_ns=0,
                          latency_ms=max(0.0, (f["arrival"] - t_sim_done) * 1e3))   # frame after sim reached t
        return out

    def snapshot(self):
        """Estimated state (PX4 EKF, world frame) + ground truth (privileged)."""
        st, gt = self.px4.state(), self.gz.ground_truth()
        lp = self.px4.latest["local_position"]
        return {
            "est_position": (self.origin + st["position"]).tolist(),
            "est_velocity": st["velocity"].tolist(),
            "est_quaternion": st["quaternion"].tolist(),
            "est_yaw": st["yaw"],
            "est_angular_velocity": st["angular_velocity"].tolist(),
            "est_valid": bool(lp.xy_valid and lp.z_valid and lp.v_xy_valid and lp.v_z_valid),
            "heading_good_for_control": bool(lp.heading_good_for_control),
            "truth_position": gt[1].tolist(),
            "truth_quaternion": gt[2].tolist(),            # wxyz, FLU body -> ENU world (privileged)
            "truth_yaw": float(frames.yaw_from_quat_enu_flu(gt[2])),
            "nav_state": self.px4.nav_state(), "armed": self.px4.armed(), "landed": self.px4.landed(),
            "sim_time": self.gz.sim_time_ns() / 1e9,
        }

    def _ticks_until(self, cond, max_s, setpoint=None, force=False, hold_s=0.0):
        """Tick until cond() has held for hold_s; returns elapsed sim seconds or raises."""
        held, elapsed = 0.0, 0.0
        while elapsed <= max_s:
            self.tick(setpoint, force)
            elapsed += self.dt
            held = held + self.dt if cond() else 0.0
            if held >= hold_s and cond():
                return elapsed
        s = self.snapshot()
        brief = {k: (np.round(v, 3).tolist() if isinstance(v, list) else v) for k, v in s.items()}
        raise SimError(f"condition not reached within {max_s:.0f} s sim; state={brief}")

    # --------------------------------------------------------------- lifecycle
    def land_and_disarm(self, max_s=60.0):
        if not self.px4.armed():
            return 0.0
        self.px4.land()                            # PX4 auto-land; our setpoints stop (not OFFBOARD)
        return self._ticks_until(lambda: self.px4.landed() and not self.px4.armed(), max_s)

    def teleport(self, xy, yaw):
        if self.px4.armed() or not self.px4.landed():
            raise SimError("refusing to teleport: UAV armed or not landed")
        pos = [float(xy[0]), float(xy[1]), self.ground_z + 0.02]
        cur = self.snapshot()["truth_yaw"]
        if abs(frames.wrap_pi(yaw - cur)) > 1e-3:
            raise SimError("refusing yaw teleport: PX4's EKF does not track ground yaw jumps")
        if not self.gz.set_pose(self.model, pos, yaw_quat(yaw)):
            raise SimError("set_pose rejected")

    def restart_estimator(self, max_s=30.0):
        """Restart PX4's ekf2 module (UAV landed + disarmed): no estimator state survives between
        episodes. M4 finding: hard collisions can leave the EKF heading biased by several degrees,
        in flight too, without converging. The EKF re-initialises its local origin at the current
        position, so the world offset (`origin`) is re-derived afterwards.
        The px4 shell commands only complete while simulation time advances, so we keep ticking."""
        if self.px4.armed() or not self.px4.landed():
            raise SimError("refusing to restart the estimator: UAV armed or not landed")
        t0 = self.gz.sim_time_ns()
        for cmd in ("stop", "start"):
            pr = subprocess.Popen([str(PX4_BIN / "px4-ekf2"), cmd], stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True)
            for _ in range(100):
                if pr.poll() is not None:
                    break
                self.tick(require_odom=False)
            else:
                pr.kill()
                raise SimError(f"px4-ekf2 {cmd} did not complete")
            if pr.returncode != 0:
                raise SimError(f"px4-ekf2 {cmd} failed: {pr.stdout.read().strip()[:200]}")
        self.px4.latest.pop("odometry", None)          # never use pre-restart estimates
        self.odom_min_us = self.gz.sim_time_ns() // 1000   # ... not even one delivered late

        def converged():
            o, lp, gt = self.px4.state(), self.px4.latest.get("local_position"), self.gz.ground_truth()
            if o is None or lp is None or not (lp.xy_valid and lp.z_valid and lp.v_xy_valid and lp.v_z_valid):
                return False
            return (abs(frames.wrap_pi(o["yaw"] - frames.yaw_from_quat_enu_flu(gt[2]))) < 0.05
                    and np.linalg.norm(o["velocity"]) < 0.1)
        held, elapsed = 0.0, 0.0
        while held < 1.0:
            self.tick(require_odom=False)
            elapsed += self.dt
            held = held + self.dt if converged() else 0.0
            if elapsed > max_s:
                raise SimError("estimator did not converge after ekf2 restart")
        st, gt = self.px4.state(), self.gz.ground_truth()
        self.origin = gt[1] - st["position"]            # new PX4 local origin in world coordinates
        return (self.gz.sim_time_ns() - t0) / 1e9

    def estimates_match(self, tol_pos=0.3, tol_yaw=0.05):
        s = self.snapshot()
        dp = np.linalg.norm(np.subtract(s["est_position"], s["truth_position"]))
        dy = abs(frames.wrap_pi(s["est_yaw"] - s["truth_yaw"]))
        return s["est_valid"] and dp < tol_pos and dy < tol_yaw

    def fly_to(self, target_world, yaw, max_s=60.0, tol=0.15, enter_offboard=False):
        """Offboard position target (env-internal procedure, never an agent action)."""
        local = np.asarray(target_world, dtype=float) - self.origin
        sp = lambda: self.px4.send_position(local, yaw)   # noqa: E731

        def stable():
            s = self.snapshot()
            return (np.linalg.norm(np.subtract(s["est_position"], target_world)) < tol
                    and np.linalg.norm(s["est_velocity"]) < 0.15
                    and abs(frames.wrap_pi(s["est_yaw"] - yaw)) < 0.05 and self.offboard())
        elapsed = 0.0
        if enter_offboard:
            for _ in range(15):                    # setpoints must stream before OFFBOARD
                self.tick(sp, force=True); elapsed += self.dt
            for i in range(100):
                if i % 5 == 0:
                    self.px4.set_offboard(); self.px4.arm()
                self.tick(sp, force=True); elapsed += self.dt
                if self.px4.armed() and self.offboard():
                    break
            else:
                raise SimError("could not arm / enter OFFBOARD")
        return elapsed + self._ticks_until(stable, max_s, sp, hold_s=1.0)

    # ------------------------------------------------------------- obstacles
    def _freeze_moving(self):
        for ob in self.moving_obs:
            self.gz.set_velocity(ob["name"], 0.0, 0.0)

    def remove_obstacles(self):
        """Park, then remove. Deleting a collision shape that took part in the previous physics
        step's contacts segfaults gz-physics/DART (GetContactsFromLastStep -> convertContact,
        reproduced in M4). So obstacles are first teleported far away (ending every contact),
        and deleted only after physics steps with no UAV contact involving them."""
        obs = self.static_obs + self.moving_obs
        if not obs:
            return
        self._freeze_moving()
        names = {ob["name"] for ob in obs}
        for i, ob in enumerate(obs):
            # Park ABOVE the ground: the ground plane is a half-space, so a dynamic (moving)
            # obstacle parked below z=0 stays in contact with it (M4 final batch: 45/48 resets).
            if not self.gz.set_pose(ob["name"], [500.0 + 5.0 * i, 500.0, 50.0], [1, 0, 0, 0]):
                raise SimError(f"could not park obstacle {ob['name']}")
        for _ in range(20):
            self.tick()
            touching = {c.split("::")[0] for _, c1, c2, _ in self.gz.pop_contacts() for c in (c1, c2)} & names
            if not touching:
                break
        else:
            raise SimError(f"parked obstacles still in contact: {sorted(touching)}")
        self.tick()                                    # one more contact-free step before deleting
        self.gz.pop_contacts()
        failed = [n for n in names if not self.gz.remove(n)]
        self.gz.untrack_all()
        self.static_obs, self.moving_obs = [], []
        self.tick()
        if failed:
            raise SimError(f"could not remove obstacles {failed}")

    def spawn_obstacles(self, static, moving):
        """Spawn a scenario's obstacles at their tau=0 poses (names made unique per episode)."""
        self.episode_tag += 1
        tag = f"_e{self.episode_tag}"
        self.static_obs = [dict(ob, name=ob["name"] + tag) for ob in static]
        self.moving_obs = [dict(ob, name=ob["name"] + tag) for ob in moving]
        for ob in self.static_obs + self.moving_obs:
            if O.is_moving(ob):
                self.gz.track(ob["name"])
            if not self.gz.spawn(O.sdf(ob, tau=0.0)):
                raise SimError(f"could not spawn obstacle {ob['name']}")
        self.tick()                                     # let Gazebo create the entities and sensors
        self._freeze_moving()

    def _drive_moving(self, tau_next, measured):
        """Feedback velocity so each moving obstacle reaches its analytic pose at tau_next."""
        for ob in self.moving_obs:
            target = O.position_at(ob, tau_next)
            cur = np.asarray(measured.get(ob["name"], O.position_at(ob, tau_next - self.dt)), float)
            v = (target - cur) / self.dt
            self.gz.set_velocity(ob["name"], v[0], v[1])

    def _categorise(self, contacts):
        """UAV contacts -> category counts and first contact time."""
        static_names = {ob["name"] for ob in self.static_obs}
        moving_names = {ob["name"] for ob in self.moving_obs}
        cats = {"ground": 0, "static": 0, "moving": 0, "other": 0}
        first = None
        for t, c1, c2, _ in contacts:
            m1, m2 = c1.split("::")[0], c2.split("::")[0]
            if self.model not in (m1, m2):
                continue
            other = m2 if m1 == self.model else m1
            key = ("ground" if other == "ground_plane" else "static" if other in static_names
                   else "moving" if other in moving_names else "other")
            cats[key] += 1
            first = t if first is None else min(first, t)
        return cats, first

    def _clearances(self, samples):
        """Minimum UAV-centre-to-obstacle-surface distance over all per-iteration samples."""
        best = {"static": float("inf"), "moving": float("inf")}
        for _, pos, others in samples:
            rel = np.array([pos[0], pos[1], pos[2] - self.ground_z])
            for ob in self.static_obs:
                best["static"] = min(best["static"], O.clearance(rel, ob))
            for ob in self.moving_obs:
                if ob["name"] in others:
                    best["moving"] = min(best["moving"], O.clearance(rel, ob, center_xy=others[ob["name"]]))
        return best

    def obstacle_positions(self):
        """Latest measured positions of moving obstacles (ground truth; never an observation)."""
        return {ob["name"]: list(self._last_measured.get(ob["name"], [np.nan, np.nan])) for ob in self.moving_obs}

    def reset(self, start, yaw, goal, strategy="land_teleport", static=(), moving=()):
        """Bring the UAV to a stable hover at `start` with heading `yaw`. Returns timings + checks."""
        t_sim0, t_wall0 = self.gz.sim_time_ns(), time.monotonic()
        phases = {}
        airborne_ok = self.px4.armed() and self.offboard() and not self.px4.landed()
        self._freeze_moving()
        if strategy == "fly_to" and airborne_ok:
            self.remove_obstacles()
            self.spawn_obstacles(static, moving)
            phases["fly_to"] = self.fly_to(start, yaw)
        else:
            if strategy not in ("land_teleport", "fly_to"):
                raise ValueError(strategy)
            self.remove_obstacles()                 # before landing: never land on an old obstacle
            phases["land"] = self.land_and_disarm()
            # Reposition only; keep the current heading. M3 finding: PX4's EKF never follows a
            # teleported yaw on the ground (error stays at the full jump), so heading changes are
            # made in flight, where the gyro tracks them.
            keep_yaw = self.snapshot()["truth_yaw"]
            self.teleport(start[:2], keep_yaw)
            phases["estimator"] = self.restart_estimator()   # fresh EKF every episode (see docstring)
            self.spawn_obstacles(static, moving)    # at tau=0 poses; moving ones frozen until the episode
            phases["takeoff"] = self.fly_to(start, keep_yaw, enter_offboard=True)
            phases["rotate"] = self.fly_to(start, yaw)
        # Strict estimator check at episode start (in flight): EKF vs ground truth within 0.2 m and
        # 0.05 rad, held for 1 s while hovering at the start pose; otherwise the reset fails and the
        # env falls back to a simulator restart.
        local = np.asarray(start, dtype=float) - self.origin
        hold = lambda: self.px4.send_position(local, yaw)   # noqa: E731
        phases["estimator_check"] = self._ticks_until(lambda: self.estimates_match(0.2, 0.05), 20.0, hold, hold_s=1.0)
        self.gz.set_pose("goal_marker", goal, [1, 0, 0, 0])   # visual only; hidden from the sensors
        # Episode starts now: clear contact history and pose buffers; obstacles move from tau = 0.
        self.gz.pop_contacts()
        self.gz.pop_samples()
        self.tau0 = None
        self._last_measured = {ob["name"]: O.position_at(ob, 0.0) for ob in self.moving_obs}
        sensors = None
        if self.sensor_kinds:
            # Initial observation: the frames rendered at the end of the reset's last decision tick
            # (obstacles of THIS episode in place, UAV hovering at the start). Earlier frames were
            # pruned by tick(), so nothing from the previous episode can be returned.
            phases["align_iterations"] = self.align_decision_phase(hold)   # normally 0
            now = self._settled_sim_time()
            if now % self.period_ns:
                raise SimError(f"reset ended off a sensor render instant ({now} ns)")
            t0 = time.monotonic()
            try:
                fr = self.gz.wait_frames(self.sensor_kinds, now, self.sensor_timeout_s)
            except TimeoutError as e:
                self.sensor_stats["timeouts"] += 1
                raise SensorTimeout(f"initial observation: {e}") from None
            sensors = self.sensor_reply(fr, now, t0)
        # The initial observation obeys the same telemetry rule as every step (official tracks).
        self.drain()
        s = self.snapshot()
        now_us = self.gz.sim_time_ns() // 1000
        telem = None
        if self.telemetry_max_age_us is not None:
            problem = self.odom_problem(now_us, self.telemetry_max_age_us)
            self._telemetry_fail(now_us * 1000, now_us, 0.0, self.px4.odom_out_of_order, problem,
                                 self.telemetry_max_age_us, problem is not None, where="at the initial observation")
            telem = self.telemetry_diag(now_us, 0.0, self.px4.odom_out_of_order, None)
        self._prev_target_us = now_us
        return {
            "strategy_used": "fly_to" if "fly_to" in phases else "land_teleport",
            "reset_sim_s": (self.gz.sim_time_ns() - t_sim0) / 1e9,
            "reset_wall_s": time.monotonic() - t_wall0,
            "phases_sim_s": phases,
            "start_error_truth_m": float(np.linalg.norm(np.subtract(s["truth_position"], start))),
            "yaw_error_truth_rad": float(frames.wrap_pi(s["truth_yaw"] - yaw)),
            "est_truth_error_m": float(np.linalg.norm(np.subtract(s["est_position"], s["truth_position"]))),
            "n_static": len(self.static_obs), "n_moving": len(self.moving_obs),
            "snapshot": s, "sensors": sensors, "sensor_stats": dict(self.sensor_stats), "telemetry": telem,
        }

    def step(self, v_enu, yaw_rate):
        """One agent decision. Returns telemetry + safety events accumulated over EVERY physics
        iteration of the step (contacts, clearance), not just the end state. If PX4 left
        OFFBOARD no setpoint is sent and `intervention` is reported."""
        if self.tau0 is None:
            self.tau0 = self.gz.sim_time_ns()
        tau = (self.gz.sim_time_ns() - self.tau0) / 1e9
        self._drive_moving(tau + self.dt, self._last_measured)
        intervention = not (self.offboard() and self.px4.armed())
        v = [float(x) for x in v_enu]
        rec = self.tick(None if intervention else (lambda: self.px4.send_velocity(v, float(yaw_rate))),
                        require_sensors=True,
                        max_odom_age_us=self.telemetry_max_age_us if self.telemetry_max_age_us is not None else 25_000)
        cats, first = self._categorise(self.gz.pop_contacts())
        samples = rec["samples"]
        for _, _, others in samples:
            self._last_measured.update({k: v_ for k, v_ in others.items()})
        clear = self._clearances(samples)
        s = self.snapshot()
        tau_end = (rec["sim_ns"] - self.tau0) / 1e9
        track_err = max((float(np.linalg.norm(np.subtract(self._last_measured[ob["name"]], O.position_at(ob, tau_end))))
                         for ob in self.moving_obs if ob["name"] in self._last_measured), default=0.0)
        s.update(odom_age_us=rec["odom_age_us"], telemetry=rec["telemetry"], intervention=intervention,
                 truth_samples=[p.tolist() for _, p, _ in samples], n_samples=len(samples),
                 contacts=cats, first_contact_ns=first, min_clearance_static=clear["static"],
                 min_clearance_moving=clear["moving"], tau=tau_end, moving_tracking_error=track_err,
                 moving_positions=self.obstacle_positions(),
                 sensors=self.sensor_reply(rec["frames"], rec["sim_ns"], rec["t_sim_done"]),
                 sensor_stats=dict(self.sensor_stats))
        return s

    def close(self):
        try:
            self.gz.unpause()
        finally:
            self.gz.close()
            self.px4.gcs.close()
            self.node.destroy_node()
            rclpy.shutdown()
