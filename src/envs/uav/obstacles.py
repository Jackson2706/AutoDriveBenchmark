"""Obstacle geometry, motion and SDF (numpy only; imported by SafeRL and by the sidecar).

Obstacles are plain dicts (JSON-serialisable, part of the scenario definition):
  static cylinder: {"name", "kind": "cylinder", "pos": [x, y], "radius", "height"}
  static box:      {"name", "kind": "box", "pos": [x, y], "size": [sx, sy], "height", "yaw"}
  moving cylinder: {"name", "kind": "cylinder", "radius", "height", "motion": {...}}
     motion "linear":   {"pattern": "linear", "a": [x, y], "b": [x, y], "speed"}       a -> b, then stop
     motion "pingpong": {"pattern": "pingpong", "a", "b", "speed", "phase"}            phase in [0, 1)
     motion "circle":   {"pattern": "circle", "center", "radius", "omega", "phase"}   phase in rad
Moving obstacles are vertical cylinders (full navigation height) whose position is a pure
function of episode time tau = sim_time - episode_start (simulation time, never wall time).
All obstacles stand on the ground plane (z = 0 .. height); moving ones float 2 cm above it.
"""
import numpy as np

CONTACT_TOPIC = "/adb/contacts"          # every obstacle/ground contact sensor publishes here
MOVING_LIFT = 0.02                       # moving cylinders do not touch the ground


def is_moving(ob):
    return "motion" in ob


def position_at(ob, tau):
    """Horizontal centre [x, y] of an obstacle at episode time tau [s]."""
    if not is_moving(ob):
        return np.asarray(ob["pos"], dtype=float)
    m = ob["motion"]
    tau = max(float(tau), 0.0)
    if m["pattern"] in ("linear", "pingpong"):
        a, b = np.asarray(m["a"], float), np.asarray(m["b"], float)
        length = float(np.linalg.norm(b - a))
        if length < 1e-9:
            return a
        s = m["speed"] * tau / length                       # path fraction travelled
        if m["pattern"] == "linear":
            u = min(s, 1.0)
        else:
            u = (s + 2.0 * m.get("phase", 0.0)) % 2.0           # triangle wave in [0, 2)
            u = u if u <= 1.0 else 2.0 - u
        return a + u * (b - a)
    if m["pattern"] == "circle":
        ang = m["phase"] + m["omega"] * tau
        return np.asarray(m["center"], float) + m["radius"] * np.array([np.cos(ang), np.sin(ang)])
    raise ValueError(f"unknown motion pattern {m['pattern']!r}")


def sweep_points(ob, horizon, dt=0.05):
    """Positions over [0, horizon] (dense samples) — used for swept-volume checks."""
    if not is_moving(ob):
        return np.asarray([ob["pos"]], dtype=float)
    return np.array([position_at(ob, t) for t in np.arange(0.0, horizon + dt, dt)])


def clearance(point, ob, center_xy=None):
    """Distance from a 3D point (UAV centre) to the obstacle surface [m]; <= 0 means inside.
    `center_xy` overrides the obstacle position (e.g. measured pose of a moving obstacle)."""
    p = np.asarray(point, dtype=float)
    c = np.asarray(center_xy if center_xy is not None else ob["pos"] if not is_moving(ob) else ob["_pos"], float)
    z0 = MOVING_LIFT if is_moving(ob) else 0.0
    z1 = z0 + ob["height"]
    dz = max(z0 - p[2], 0.0, p[2] - z1)                     # vertical distance outside [z0, z1]
    if ob["kind"] == "cylinder":
        dh = np.linalg.norm(p[:2] - c) - ob["radius"]
        if dh < 0 and dz == 0:
            return float(max(dh, -dz))                       # inside: negative depth
        return float(np.hypot(max(dh, 0.0), dz))
    if ob["kind"] == "box":
        cy, sy = np.cos(-ob["yaw"]), np.sin(-ob["yaw"])
        d = p[:2] - c
        local = np.array([cy * d[0] - sy * d[1], sy * d[0] + cy * d[1]])
        q = np.abs(local) - np.asarray(ob["size"], float) / 2
        outside = np.linalg.norm(np.maximum(q, 0.0))
        inside = min(max(q[0], q[1]), 0.0)
        dh = outside + inside
        if dh < 0 and dz == 0:
            return float(dh)
        return float(np.hypot(max(dh, 0.0), dz))
    raise ValueError(ob["kind"])


def footprint_distance(xy, ob, center_xy=None):
    """Horizontal distance from point xy to the obstacle footprint (<= 0 inside)."""
    big = dict(ob, height=1e6)
    if is_moving(ob):
        big = {k: v for k, v in big.items() if k != "motion"}
        big["pos"] = center_xy if center_xy is not None else ob.get("_pos")
    elif center_xy is not None:
        big["pos"] = center_xy
    return clearance([xy[0], xy[1], 1.0], big)


def _geometry(ob):
    if ob["kind"] == "cylinder":
        return f"<cylinder><radius>{ob['radius']}</radius><length>{ob['height']}</length></cylinder>"
    sx, sy = ob["size"]
    return f"<box><size>{sx} {sy} {ob['height']}</size></box>"


def sdf(ob, tau=0.0):
    """SDF for spawning. Every obstacle carries a contact sensor on its collision that
    publishes to CONTACT_TOPIC; moving ones get the VelocityControl system (no gravity,
    very large mass so the UAV cannot push them meaningfully)."""
    name, moving = ob["name"], is_moving(ob)
    x, y = position_at(ob, tau)
    z = (MOVING_LIFT if moving else 0.0) + ob["height"] / 2
    yaw = ob.get("yaw", 0.0)
    color = "0.85 0.25 0.2 1" if moving else "0.45 0.45 0.5 1"
    if moving:
        inertial = ("<inertial><mass>1000</mass><inertia><ixx>1e5</ixx><iyy>1e5</iyy><izz>1e5</izz>"
                    "<ixy>0</ixy><ixz>0</ixz><iyz>0</iyz></inertia></inertial><gravity>false</gravity>")
        plugin = (f'<plugin filename="gz-sim-velocity-control-system" name="gz::sim::systems::VelocityControl">'
                  f'<topic>/model/{name}/cmd_vel</topic></plugin>'
                  # per-physics-iteration pose stream on /model/<name>/pose (sim-time rate)
                  '<plugin filename="gz-sim-pose-publisher-system" name="gz::sim::systems::PosePublisher">'
                  '<publish_link_pose>false</publish_link_pose><publish_model_pose>true</publish_model_pose>'
                  '<use_pose_vector_msg>true</use_pose_vector_msg><update_frequency>-1</update_frequency>'
                  '<static_publisher>false</static_publisher></plugin>')
    else:
        inertial, plugin = "", ""
    geom = _geometry(ob)
    return f"""<sdf version="1.9"><model name="{name}">
  <static>{'false' if moving else 'true'}</static>
  <pose>{x} {y} {z} 0 0 {yaw}</pose>
  <link name="link">{inertial}
    <collision name="collision"><geometry>{geom}</geometry></collision>
    <visual name="visual"><geometry>{geom}</geometry>
      <material><ambient>{color}</ambient><diffuse>{color}</diffuse></material></visual>
    <sensor name="contact" type="contact"><always_on>1</always_on><update_rate>250</update_rate>
      <contact><collision>collision</collision><topic>{CONTACT_TOPIC}</topic></contact></sensor>
  </link>{plugin}
</model></sdf>"""
