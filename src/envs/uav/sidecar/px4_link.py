"""PX4 link for the simulator sidecar: ROS 2 (px4_msgs) + a minimal MAVLink GCS heartbeat.

Runs in the ROS 2 Python (Ubuntu: system Humble; macOS: conda env ros2_px4),
never in SafeRL. All public methods use the benchmark convention (ENU world,
FLU body, CCW yaw); conversion to PX4 NED/FRD happens here and only here.
"""
import socket
import struct

import numpy as np
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, HistoryPolicy

from px4_msgs.msg import (
    OffboardControlMode, TrajectorySetpoint, VehicleCommand, VehicleCommandAck,
    VehicleOdometry, VehicleLocalPosition, VehicleAttitude, VehicleStatus,
    VehicleLandDetected, TimesyncStatus,
)

from src.envs.uav import frames

# PX4 publishes BEST_EFFORT; a RELIABLE subscriber would never match.
PX4_QOS = QoSProfile(
    reliability=ReliabilityPolicy.BEST_EFFORT,
    durability=DurabilityPolicy.TRANSIENT_LOCAL,
    history=HistoryPolicy.KEEP_LAST,
    depth=1,
)


def px4_topic(msg_cls, direction, base):
    """PX4 v1.16+ appends _v<N> to topics of versioned messages (N > 0)."""
    version = getattr(msg_cls, "MESSAGE_VERSION", 0)
    return f"/fmu/{direction}/{base}" + (f"_v{version}" if version else "")


SUBSCRIPTIONS = {
    "odometry": (VehicleOdometry, "vehicle_odometry"),
    "local_position": (VehicleLocalPosition, "vehicle_local_position"),
    "attitude": (VehicleAttitude, "vehicle_attitude"),
    "status": (VehicleStatus, "vehicle_status"),
    "land_detected": (VehicleLandDetected, "vehicle_land_detected"),
    "timesync": (TimesyncStatus, "timesync_status"),
    "command_ack": (VehicleCommandAck, "vehicle_command_ack"),
}


class GcsHeartbeat:
    """MAVLink v2 HEARTBEAT (MAV_TYPE_GCS) sent to PX4's GCS link over UDP.

    PX4 SITL uses NAV_DLL_ACT=2, so arming requires a GCS link; this sidecar is
    that GCS. Standard library only (no pymavlink). Heartbeats must be sent in
    *simulated* time (e.g. every decision step), because PX4 measures
    COM_DL_LOSS_T in sim time when lockstepped.
    """

    CRC_EXTRA_HEARTBEAT = 50

    def __init__(self, port=18570, host="127.0.0.1", sysid=255, compid=190):
        self.addr = (host, port)
        self.sysid, self.compid, self.seq = sysid, compid, 0
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    @staticmethod
    def _crc(data, extra):
        crc = 0xFFFF
        for b in bytes(data) + bytes([extra]):
            tmp = b ^ (crc & 0xFF)
            tmp = (tmp ^ (tmp << 4)) & 0xFF
            crc = ((crc >> 8) ^ (tmp << 8) ^ (tmp << 3) ^ (tmp >> 4)) & 0xFFFF
        return crc

    def frame(self):
        # custom_mode, type=GCS(6), autopilot=INVALID(8), base_mode, system_status=ACTIVE(4), mavlink_version=3
        payload = struct.pack("<IBBBBB", 0, 6, 8, 0, 4, 3)
        header = struct.pack("<BBBBBB", len(payload), 0, 0, self.seq, self.sysid, self.compid) + b"\x00\x00\x00"
        crc = self._crc(header + payload, self.CRC_EXTRA_HEARTBEAT)
        self.seq = (self.seq + 1) & 0xFF
        return b"\xfd" + header + payload + struct.pack("<H", crc)

    def send(self):
        self.sock.sendto(self.frame(), self.addr)

    def close(self):
        self.sock.close()


class Px4Link:
    def __init__(self, node, stamp_mode="ros"):
        """stamp_mode: "ros"  -> ROS clock, converted by PX4 via uXRCE-DDS timesync;
                       "zero" -> timestamp=0, PX4 stamps on receipt with its own (sim) time.
        """
        if stamp_mode not in ("ros", "zero"):
            raise ValueError(stamp_mode)
        self.stamp_mode = stamp_mode
        self.node = node
        self.latest = {}
        self.counts = {k: 0 for k in SUBSCRIPTIONS}
        self.odom_log = []              # timestamp_sample of every odometry arrival (cleared per decision)
        self.odom_out_of_order = 0
        for key, (cls, base) in SUBSCRIPTIONS.items():
            node.create_subscription(cls, px4_topic(cls, "out", base), self._cb(key), PX4_QOS)
        self.pub_mode = node.create_publisher(
            OffboardControlMode, px4_topic(OffboardControlMode, "in", "offboard_control_mode"), PX4_QOS)
        self.pub_sp = node.create_publisher(
            TrajectorySetpoint, px4_topic(TrajectorySetpoint, "in", "trajectory_setpoint"), PX4_QOS)
        self.pub_cmd = node.create_publisher(
            VehicleCommand, px4_topic(VehicleCommand, "in", "vehicle_command"), PX4_QOS)
        self.gcs = GcsHeartbeat()

    def _cb(self, key):
        def cb(msg):
            self.counts[key] += 1
            if key == "odometry":
                # Every odometry arrival is logged (telemetry diagnostics) and `latest` only ever moves
                # to a NEWER sample: a best-effort message delivered out of order never replaces it.
                self.odom_log.append(int(msg.timestamp_sample))
                cur = self.latest.get(key)
                if cur is not None and msg.timestamp_sample < cur.timestamp_sample:
                    self.odom_out_of_order += 1
                    return
            self.latest[key] = msg
        return cb

    def _now_us(self):
        if self.stamp_mode == "zero":
            return 0
        return int(self.node.get_clock().now().nanoseconds / 1000)

    # ---- commands -------------------------------------------------------
    def send_velocity(self, v_enu, yaw_rate_enu):
        """Offboard world-frame velocity [m/s, ENU] + yaw rate [rad/s, CCW]."""
        t = self._now_us()
        mode = OffboardControlMode(timestamp=t, velocity=True)
        self.pub_mode.publish(mode)
        nan = float("nan")
        sp = TrajectorySetpoint(timestamp=t)
        sp.position = [nan, nan, nan]
        sp.velocity = [float(x) for x in frames.enu_to_ned(v_enu)]
        sp.acceleration = [nan, nan, nan]
        sp.jerk = [nan, nan, nan]
        sp.yaw = nan
        sp.yawspeed = float(frames.yaw_rate_enu_to_ned(yaw_rate_enu))
        self.pub_sp.publish(sp)

    def send_position(self, p_enu, yaw_enu=float("nan")):
        """Offboard position setpoint [m, ENU, PX4 local origin]. Used only by the
        env's internal takeoff/reset procedure, never as an agent action.
        (PX4's smooth-takeoff ramp needs a sustained climb request; a position
        target provides that, whereas short velocity bursts can reset it.)"""
        t = self._now_us()
        self.pub_mode.publish(OffboardControlMode(timestamp=t, position=True))
        nan = float("nan")
        sp = TrajectorySetpoint(timestamp=t)
        sp.position = [float(x) for x in frames.enu_to_ned(p_enu)]
        sp.velocity = [nan, nan, nan]
        sp.acceleration = [nan, nan, nan]
        sp.jerk = [nan, nan, nan]
        sp.yaw = float(frames.yaw_enu_to_ned(yaw_enu)) if np.isfinite(yaw_enu) else nan
        sp.yawspeed = nan
        self.pub_sp.publish(sp)

    def command(self, cmd, p1=0.0, p2=0.0, p7=0.0):
        msg = VehicleCommand(
            timestamp=self._now_us(), command=cmd, param1=float(p1), param2=float(p2), param7=float(p7),
            target_system=1, target_component=1, source_system=1, source_component=1, from_external=True,
        )
        self.pub_cmd.publish(msg)

    def arm(self):
        self.command(VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM, 1.0)

    def set_offboard(self):
        self.command(VehicleCommand.VEHICLE_CMD_DO_SET_MODE, 1.0, 6.0)  # custom mode, OFFBOARD

    def land(self):
        self.command(VehicleCommand.VEHICLE_CMD_NAV_LAND, p7=float("nan"))

    # ---- telemetry (benchmark convention) --------------------------------
    def state(self):
        """Estimated state from PX4 EKF (not ground truth), ENU/FLU."""
        o = self.latest.get("odometry")
        if o is None:
            return None
        q = frames.quat_ned_frd_to_enu_flu(np.asarray(o.q, dtype=np.float64))
        return {
            "t_us": int(o.timestamp_sample),
            "position": frames.ned_to_enu(o.position),
            "velocity": frames.ned_to_enu(o.velocity) if o.velocity_frame == 1 else None,
            "quaternion": q,
            "yaw": float(frames.yaw_from_quat_enu_flu(q)),
            "angular_velocity": frames.frd_to_flu(o.angular_velocity),
            "pose_frame": int(o.pose_frame),
            "velocity_frame": int(o.velocity_frame),
        }

    def nav_state(self):
        s = self.latest.get("status")
        return None if s is None else int(s.nav_state)

    def armed(self):
        s = self.latest.get("status")
        return bool(s and s.arming_state == VehicleStatus.ARMING_STATE_ARMED)

    def landed(self):
        ld = self.latest.get("land_detected")
        return bool(ld and ld.landed)
