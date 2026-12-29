"""Gazebo Transport link for the simulator sidecar: clock, ground truth, world stepping.

Uses the gz-transport13 / gz-msgs10 Python bindings directly (no ros_gz).
Ground truth here is simulator-privileged: use it for safety evaluation and
validation only, never as an agent observation unless explicitly configured.
"""
import threading
import time

import numpy as np
from gz.transport13 import Node
from gz.msgs10.boolean_pb2 import Boolean
from gz.msgs10.clock_pb2 import Clock
from gz.msgs10.contacts_pb2 import Contacts
from gz.msgs10.entity_factory_pb2 import EntityFactory
from gz.msgs10.entity_pb2 import Entity
from gz.msgs10.entity_plugin_v_pb2 import EntityPlugin_V
from gz.msgs10.image_pb2 import Image
from gz.msgs10.laserscan_pb2 import LaserScan
from gz.msgs10.twist_pb2 import Twist
from gz.msgs10.physics_pb2 import Physics
from gz.msgs10.pose_pb2 import Pose
from gz.msgs10.pose_v_pb2 import Pose_V
from gz.msgs10.world_control_pb2 import WorldControl


class GzLink:
    def __init__(self, world="default", model="x500_0", contact_topic="/adb/contacts"):
        self.world, self.model = world, model
        self.node = Node()
        self._lock = threading.Lock()
        self._sim_ns = None
        self._pose = None          # (sim_ns, position ENU, quaternion wxyz)
        self._samples = []         # every ground-truth pose received since last pop_samples()
        self.tracked = set()       # moving obstacles whose per-iteration poses are recorded
        self._obs_buf = {}         # name -> {sim_ns: (x, y)}
        self.model_id = None       # Gazebo entity id of the UAV model (from pose messages)
        self._contacts = []        # (sim_ns, collision1, collision2, max depth) since last pop
        self.contact_msgs = 0
        self._pubs = {}
        self.clock_msgs = 0
        self._topics = [f"/world/{world}/clock", f"/world/{world}/dynamic_pose/info", contact_topic]
        if not self.node.subscribe(Clock, f"/world/{world}/clock", self._on_clock):
            raise RuntimeError("cannot subscribe to world clock")
        if not self.node.subscribe(Pose_V, f"/world/{world}/dynamic_pose/info", self._on_pose):
            raise RuntimeError("cannot subscribe to dynamic poses")
        if not self.node.subscribe(Contacts, contact_topic, self._on_contacts):
            raise RuntimeError("cannot subscribe to contacts")

    def _on_clock(self, msg):
        with self._lock:
            self._sim_ns = msg.sim.sec * 1_000_000_000 + msg.sim.nsec
            self.clock_msgs += 1

    # dynamic_pose/info is throttled in WALL time by Gazebo's SceneBroadcaster (~6 msgs per 0.1 s at
    # RTF 1, 0-1 at RTF 10): used only for the latest pose. Per-iteration samples come from the
    # PosePublisher streams below (sim-time rate, every physics step).
    def _on_pose(self, msg):
        t = msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nsec
        for p in msg.pose:
            if p.name == self.model:
                pos = np.array([p.position.x, p.position.y, p.position.z])
                q = np.array([p.orientation.w, p.orientation.x, p.orientation.y, p.orientation.z])
                with self._lock:
                    self.model_id = p.id
                    if self._pose is None or t >= self._pose[0]:
                        self._pose = (t, pos, q)
                return

    @staticmethod
    def _stamp(msg, p):
        h = p.header if p.HasField("header") else msg.header      # PosePublisher stamps each pose
        return h.stamp.sec * 1_000_000_000 + h.stamp.nsec

    def _on_uav_pose(self, msg):
        for p in msg.pose:
            if p.name == self.model:
                t = self._stamp(msg, p)
                pos = np.array([p.position.x, p.position.y, p.position.z])
                q = np.array([p.orientation.w, p.orientation.x, p.orientation.y, p.orientation.z])
                with self._lock:
                    self._pose = (t, pos, q)
                    self._samples.append((t, pos))
                return

    def _on_obstacle_pose(self, name):
        def cb(msg):
            for p in msg.pose:
                if p.name == name:
                    t = self._stamp(msg, p)
                    with self._lock:
                        self._obs_buf.setdefault(name, {})[t] = (p.position.x, p.position.y)
                    return
        return cb

    POSE_PUBLISHER_XML = ("<publish_link_pose>false</publish_link_pose><publish_model_pose>true</publish_model_pose>"
                          "<use_pose_vector_msg>true</use_pose_vector_msg><update_frequency>-1</update_frequency>"
                          "<static_publisher>false</static_publisher>")

    def attach_uav_pose_publisher(self, timeout_ms=5000):
        """Attach Gazebo's PosePublisher to the (unmodified PX4) UAV model at runtime:
        one pose per physics iteration on /world/<world>/model/<model>/pose."""
        if self.model_id is None:
            return False
        req = EntityPlugin_V()        # the service resolves the target by entity id, not by name
        req.entity.id, req.entity.name, req.entity.type = self.model_id, self.model, Entity.MODEL
        pl = req.plugins.add()
        pl.name, pl.filename, pl.innerxml = "gz::sim::systems::PosePublisher", "gz-sim-pose-publisher-system", \
            self.POSE_PUBLISHER_XML
        ok, rep = self.node.request(f"/world/{self.world}/entity/system/add", req, EntityPlugin_V, Boolean, timeout_ms)
        if not (ok and rep.data):
            return False
        topic = f"/world/{self.world}/model/{self.model}/pose"     # PosePublisher's scoped topic
        self._topics.append(topic)
        return self.node.subscribe(Pose_V, topic, self._on_uav_pose)

    def track(self, name):
        """Record per-iteration poses of a moving obstacle (its SDF carries a PosePublisher)."""
        if name not in self.tracked:
            self.tracked.add(name)
            topic = f"/model/{name}/pose"   # SDF-embedded PosePublisher: unscoped (runtime-attached: scoped)
            self._topics.append(topic)
            self.node.subscribe(Pose_V, topic, self._on_obstacle_pose(name))

    def untrack_all(self):
        for name in list(self.tracked):
            topic = f"/model/{name}/pose"
            self.node.unsubscribe(topic)
            if topic in self._topics:
                self._topics.remove(topic)
        with self._lock:
            self.tracked, self._obs_buf = set(), {}

    # ------------------------------------------------------------ camera / LiDAR (Milestone 5)
    # Frames are keyed by their SIMULATION timestamp (header.stamp). The sidecar asks for the frame
    # whose stamp equals the decision's end time; anything else (older, duplicated) is never returned.
    def enable_sensors(self, topics):
        """topics: {"camera": topic, "lidar": topic} (either may be missing)."""
        self._frames = {k: {} for k in topics}
        self.frame_counts = {k: 0 for k in topics}
        for kind, topic in topics.items():
            cls, cb = (Image, self._on_camera) if kind == "camera" else (LaserScan, self._on_lidar)
            if not self.node.subscribe(cls, topic, cb):
                raise RuntimeError(f"cannot subscribe to {kind} topic {topic}")
            self._topics.append(topic)

    def _on_camera(self, msg):
        t = msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nsec
        frame = {"width": msg.width, "height": msg.height, "pixel_format": msg.pixel_format_type,
                 "step": msg.step, "data": bytes(msg.data), "arrival": time.monotonic()}
        with self._lock:
            self._frames["camera"][t] = frame
            self.frame_counts["camera"] += 1

    def _on_lidar(self, msg):
        t = msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nsec
        frame = {"count": msg.count, "vertical_count": msg.vertical_count,
                 "ranges": np.asarray(msg.ranges, dtype=np.float32).tobytes(), "arrival": time.monotonic()}
        with self._lock:
            self._frames["lidar"][t] = frame
            self.frame_counts["lidar"] += 1

    def prune_frames(self, before_ns):
        """Drop frames stamped before `before_ns` (they belong to earlier decisions)."""
        with self._lock:
            for buf in getattr(self, "_frames", {}).values():
                for t in [t for t in buf if t < before_ns]:
                    del buf[t]

    def wait_frames(self, kinds, stamp_ns, timeout_s):
        """Block (wall-clock watchdog only) until every sensor in `kinds` has a frame stamped exactly
        `stamp_ns`. Returns {kind: frame}; raises TimeoutError naming the missing sensors and the
        newest stamps seen, so a stale frame can never be returned silently."""
        deadline = time.monotonic() + timeout_s
        while True:
            with self._lock:
                got = {k: self._frames[k].get(stamp_ns) for k in kinds}
                if all(v is not None for v in got.values()):
                    return got
                newest = {k: max(self._frames[k], default=None) for k in kinds}
            if time.monotonic() > deadline:
                missing = [k for k, v in got.items() if v is None]
                raise TimeoutError(f"no {missing} frame stamped {stamp_ns / 1e9:.3f}s within {timeout_s:.1f}s wall "
                                   f"(newest stamps: {newest})")
            time.sleep(0.0005)

    def _on_contacts(self, msg):
        t = msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nsec
        rows = [(t, c.collision1.name, c.collision2.name, max([d for d in c.depth] or [0.0])) for c in msg.contact]
        with self._lock:
            self._contacts.extend(rows)
            self.contact_msgs += 1

    def pop_contacts(self):
        with self._lock:
            out, self._contacts = self._contacts, []
        return out

    def spawn(self, sdf_string, timeout_ms=5000):
        req = EntityFactory(sdf=sdf_string, allow_renaming=False)
        ok, rep = self.node.request(f"/world/{self.world}/create", req, EntityFactory, Boolean, timeout_ms)
        return bool(ok and rep.data)

    def remove(self, name, timeout_ms=5000):
        req = Entity(name=name, type=Entity.MODEL)
        ok, rep = self.node.request(f"/world/{self.world}/remove", req, Entity, Boolean, timeout_ms)
        return bool(ok and rep.data)

    def set_velocity(self, name, vx, vy):
        topic = f"/model/{name}/cmd_vel"
        if topic not in self._pubs:
            self._pubs[topic] = self.node.advertise(topic, Twist)
        msg = Twist()
        msg.linear.x, msg.linear.y = float(vx), float(vy)
        return self._pubs[topic].publish(msg)

    def close(self):
        """Unsubscribe before interpreter shutdown (a gz callback during Python
        finalization aborts the process)."""
        for t in self._topics:
            self.node.unsubscribe(t)
        self._topics = []

    def sim_time_ns(self):
        with self._lock:
            return self._sim_ns

    def pop_samples(self):
        """Per-iteration samples since the previous call: [(sim_ns, uav_pos, {obstacle: (x, y)})],
        obstacle poses paired with the UAV sample of the same simulation timestamp."""
        with self._lock:
            uav, self._samples = self._samples, []
            buf, self._obs_buf = self._obs_buf, {n: {} for n in self.tracked}
        return [(t, pos, {n: b[t] for n, b in buf.items() if t in b}) for t, pos in uav]

    def ground_truth(self):
        with self._lock:
            return self._pose

    def control(self, pause=None, multi_step=0, timeout_ms=2000):
        req = WorldControl()
        if pause is not None:
            req.pause = pause
        if multi_step:
            req.multi_step = multi_step
        ok, rep = self.node.request(f"/world/{self.world}/control", req, WorldControl, Boolean, timeout_ms)
        return bool(ok and rep.data)

    def set_real_time_factor(self, rtf, max_step_size=0.004, timeout_ms=2000):
        """Pace of Gazebo stepping (also applies to multi_step). Keeps the 4 ms step.
        Changes no PX4 parameters (unlike PX4_SIM_SPEED_FACTOR)."""
        req = Physics(max_step_size=max_step_size, real_time_factor=rtf)
        req.gravity.z = -9.8          # set_physics replaces gravity; keep the world's value
        ok, rep = self.node.request(f"/world/{self.world}/set_physics", req, Physics, Boolean, timeout_ms)
        return bool(ok and rep.data)

    def set_pose(self, name, position, quat_wxyz, timeout_ms=2000):
        """Teleport an entity. Callers must guarantee the UAV is DISARMED and landed
        (the env never teleports an armed vehicle); also used for the goal marker."""
        req = Pose(name=name)
        req.position.x, req.position.y, req.position.z = (float(v) for v in position)
        req.orientation.w, req.orientation.x, req.orientation.y, req.orientation.z = (float(v) for v in quat_wxyz)
        ok, rep = self.node.request(f"/world/{self.world}/set_pose", req, Pose, Boolean, timeout_ms)
        return bool(ok and rep.data)

    def pause(self):
        return self.control(pause=True)

    def unpause(self):
        return self.control(pause=False)

    def step(self, n_iterations, timeout_s=10.0):
        """Advance exactly n physics iterations while paused; block until the clock shows it.

        Returns the new sim time [ns]. Raises on timeout (sim/PX4 stalled).
        """
        start = self.sim_time_ns()
        if not self.control(pause=True, multi_step=n_iterations):
            raise RuntimeError("world control multi_step rejected")
        return self.wait_sim_time(start, n_iterations, timeout_s)

    def wait_sim_time(self, start_ns, n_iterations, timeout_s, step_ns=4_000_000):
        target = start_ns + n_iterations * step_ns
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            t = self.sim_time_ns()
            if t is not None and t >= target:
                return t
            time.sleep(0.0005)
        raise TimeoutError(f"sim time stuck at {self.sim_time_ns()} (target {target})")
