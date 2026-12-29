"""Observation tracks for X500Goal0-3 (Milestone 5). numpy + gymnasium only (runs in SafeRL).

Conventions follow the MetaDrive tracks of this benchmark:
  * vector parts are float32 in [0, 1] (MetaDrive's State/LidarState observations);
  * images are uint8 (height, width, channels, stack_size), oldest frame first, newest last
    (MetaDrive ImageObservation: np.roll(..., -1) then state[..., -1] = new frame);
  * Camera / Multimodal are Dict(state=..., image=...) (CameraStateObservation / LidarRGBObservation).

Tracks:
  vector      Box(0, 1, (18 + 576,), float32)                = state | lidar
  camera      Dict(state=Box(0, 1, (18,)), image=Box(0, 255, (128, 128, 3, 3), uint8))
  multimodal  Dict(state=Box(0, 1, (18 + 576,)), image=same as camera)
  state_prototype  the M3/M4 raw 16-D development observation (kept for regression; not official)

STATE (18), all from the PX4 EKF estimate except the goal (task information):
  idx    quantity                      frame                        raw range -> [0, 1]
  0-2    position x, y, z              world ENU; z = height above   x,y: arena [-L/2, L/2];
                                       the ground plane [m]          z: [0, flight_ceiling]
  3-5    linear velocity               world ENU [m/s]               [-v_max_obs, v_max_obs]
  6-8    body x axis (forward)         unit vector in world ENU      [-1, 1]
  9-11   body y axis (left)            unit vector in world ENU      [-1, 1]
  12-14  angular velocity              body FLU [rad/s]              [-w_max_obs, w_max_obs]
  15-17  goal - position               world ENU [m]                 x,y: [-L, L]; z: [-ceiling, ceiling]
Orientation uses the first two columns of the rotation matrix (continuous "6-D" representation:
no wrap-around and no quaternion sign ambiguity). Every component is clipped to its raw range,
then mapped linearly: (clip(x, lo, hi) - lo) / (hi - lo). Clipping events are counted in info.

LIDAR (576 = 8 rows x 72 columns), row-major:
  row r = elevation, bottom to top: -30, -21.4, ..., +30 deg (configurable);
  column c = azimuth 5 c deg, counter-clockwise from body +x (front): c=0 front, 18 left,
  36 rear, 54 right (re-ordered from Gazebo's order, which starts at -180 deg);
  the sensor is body-fixed (rolls/pitches/yaws with the UAV), 0.54 m above the model origin.
  value = clip(range, min_range, max_range) / max_range in [min_range / max_range, 1];
  no return (+inf, or beyond max_range) -> 1.0; -inf or below min_range -> min_range / max_range;
  NaN -> 1.0 and counted (none observed in M5).
"""
import numpy as np

try:
    import gymnasium as gym
except ImportError:            # sidecar runtime (validation tools reuse the frame decoders, no spaces)
    gym = None

STATE_DIM = 18
# state component groups (index ranges) used to report which quantities were clipped
STATE_GROUPS = {"position": (0, 3), "velocity": (3, 6), "orientation": (6, 12), "angular_velocity": (12, 15),
                "goal_relative": (15, 18)}
TRACKS = ("vector", "camera", "multimodal", "state_prototype")
SENSORS_FOR_TRACK = {"vector": ("lidar",), "camera": ("camera",), "multimodal": ("lidar", "camera"),
                     "state_prototype": ()}


def rotation_6d(q_wxyz):
    """First two columns of R (FLU body -> ENU world) from a unit quaternion (w, x, y, z)."""
    w, x, y, z = (float(v) for v in q_wxyz)
    bx = [1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)]
    by = [2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)]
    return np.array(bx + by)


class StateObservation:
    """Normalised 18-D UAV state (PX4 estimate + relative goal)."""

    def __init__(self, arena_size, flight_ceiling, v_max=5.0, w_max=4.0):
        hx, hy = float(arena_size[0]) / 2, float(arena_size[1]) / 2
        c = float(flight_ceiling)
        self.lo = np.array([-hx, -hy, 0.0] + [-v_max] * 3 + [-1.0] * 6 + [-w_max] * 3 + [-2 * hx, -2 * hy, -c])
        self.hi = np.array([hx, hy, c] + [v_max] * 3 + [1.0] * 6 + [w_max] * 3 + [2 * hx, 2 * hy, c])
        self.space = None if gym is None else gym.spaces.Box(0.0, 1.0, shape=(STATE_DIM,), dtype=np.float32)

    def raw(self, est_position, est_velocity, est_quaternion, est_angular_velocity, goal, ground_plane_z=0.0):
        p = np.asarray(est_position, float)
        pos = p - np.array([0.0, 0.0, ground_plane_z])
        return np.concatenate([pos, est_velocity, rotation_6d(est_quaternion), est_angular_velocity,
                               np.asarray(goal, float) - p])

    def normalise(self, raw):
        clipped = np.clip(raw, self.lo, self.hi)
        n_clip = int(np.sum(clipped != raw))
        return ((clipped - self.lo) / (self.hi - self.lo)).astype(np.float32), n_clip


class LidarObservation:
    """Normalised 3-D LiDAR ranges (front-first azimuth order)."""

    def __init__(self, lidar_cfg):
        self.nh, self.nv = int(lidar_cfg["horizontal_samples"]), int(lidar_cfg["vertical_samples"])
        self.rmin, self.rmax = float(lidar_cfg["min_range"]), float(lidar_cfg["max_range"])
        self.dim = self.nh * self.nv
        self.space = None if gym is None else gym.spaces.Box(0.0, 1.0, shape=(self.dim,), dtype=np.float32)
        self.shift = self.nh // 2          # Gazebo column 0 = -180 deg -> our column 0 = 0 deg (front)

    def ranges_from_bytes(self, frame):
        r = np.frombuffer(frame["ranges"], dtype=np.float32)
        if r.size != self.dim or frame["count"] != self.nh or frame["vertical_count"] != self.nv:
            raise ValueError(f"LiDAR frame {frame['count']}x{frame['vertical_count']} ({r.size}) does not match "
                             f"the configured {self.nh}x{self.nv}")
        return np.roll(r.reshape(self.nv, self.nh), -self.shift, axis=1)       # rows x front-first columns

    def normalise(self, ranges_2d):
        r = np.asarray(ranges_2d, dtype=np.float64).copy()
        n_nan = int(np.isnan(r).sum())
        r[np.isnan(r) | (r == np.inf) | (r > self.rmax)] = self.rmax
        r[(r == -np.inf) | (r < self.rmin)] = self.rmin
        return (r / self.rmax).astype(np.float32).reshape(-1), n_nan


class ImageStack:
    """uint8 (H, W, C, S) frame stack. reset(): zero history + the fresh initial frame in slot -1."""

    def __init__(self, width, height, stack_size=3, channels=3):
        self.shape = (int(height), int(width), int(channels), int(stack_size))
        self.space = None if gym is None else gym.spaces.Box(0, 255, shape=self.shape, dtype=np.uint8)
        self.state = np.zeros(self.shape, dtype=np.uint8)

    def frame_from_bytes(self, frame):
        h, w, c = self.shape[:3]
        if frame["width"] != w or frame["height"] != h or frame["step"] != w * c or len(frame["data"]) != h * w * c:
            raise ValueError(f"camera frame {frame['width']}x{frame['height']} step {frame['step']} does not match "
                             f"the configured {w}x{h}x{c}")
        return np.frombuffer(frame["data"], dtype=np.uint8).reshape(h, w, c)

    def reset(self, first_frame):
        self.state = np.zeros(self.shape, dtype=np.uint8)       # no frame of a previous episode survives
        self.state[..., -1] = first_frame
        return self.state.copy()

    def push(self, frame):
        self.state = np.roll(self.state, -1, axis=-1)
        self.state[..., -1] = frame
        return self.state.copy()


class TrackObservation:
    """Builds one track's observation from a sidecar snapshot (+ sensor frames)."""

    def __init__(self, track, arena_size, flight_ceiling, sensors_cfg, camera_stack=3):
        if track not in TRACKS:
            raise ValueError(f"unknown observation_track {track!r}; expected one of {TRACKS}")
        self.track = track
        self.state = StateObservation(arena_size, flight_ceiling)
        self.lidar = LidarObservation(sensors_cfg["lidar"]) if "lidar" in SENSORS_FOR_TRACK[track] else None
        cam = sensors_cfg["camera"]
        self.image = ImageStack(cam["width"], cam["height"], camera_stack) if "camera" in SENSORS_FOR_TRACK[track] \
            else None
        self.stats = {}

    @property
    def sensor_kinds(self):
        return SENSORS_FOR_TRACK[self.track]

    @property
    def space(self):
        if self.track == "vector":
            return gym.spaces.Box(0.0, 1.0, shape=(STATE_DIM + self.lidar.dim,), dtype=np.float32)
        if self.track == "camera":
            return gym.spaces.Dict({"state": self.state.space, "image": self.image.space})
        if self.track == "multimodal":
            return gym.spaces.Dict({"state": gym.spaces.Box(0.0, 1.0, shape=(STATE_DIM + self.lidar.dim,),
                                                            dtype=np.float32), "image": self.image.space})
        raise ValueError("state_prototype space is defined by the env")

    def build(self, snap, goal, sensors, first, ground_plane_z=0.0):
        """`first`: initial observation of an episode (frame stack reset)."""
        raw = self.state.raw(snap["est_position"], snap["est_velocity"], snap["est_quaternion"],
                             snap["est_angular_velocity"], goal, ground_plane_z)
        state, n_clip = self.state.normalise(raw)
        out = (raw < self.state.lo) | (raw > self.state.hi)
        self.stats = {"state_clipped": n_clip, "lidar_nan": 0,
                      "state_clipped_groups": [g for g, (a, b) in STATE_GROUPS.items() if out[a:b].any()]}
        vec = state
        if self.lidar is not None:
            lid, n_nan = self.lidar.normalise(self.lidar.ranges_from_bytes(sensors["lidar"]))
            self.stats["lidar_nan"] = n_nan
            vec = np.concatenate([state, lid])
        if self.image is None:
            return vec
        frame = self.image.frame_from_bytes(sensors["camera"])
        img = self.image.reset(frame) if first else self.image.push(frame)
        return {"state": vec, "image": img}
