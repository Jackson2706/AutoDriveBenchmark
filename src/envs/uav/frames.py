"""Coordinate conventions for the X500 benchmark (numpy only, no ROS imports).

Benchmark-facing convention (what the env and agents see):
    world frame  : ENU  (x = East,    y = North, z = Up)
    body frame   : FLU  (x = Forward, y = Left,  z = Up)
    yaw          : ENU heading, 0 = facing East, positive counter-clockwise
    yaw_rate     : positive counter-clockwise (seen from above)

PX4 convention (what goes over px4_msgs):
    world frame  : NED  (x = North, y = East, z = Down)
    body frame   : FRD  (x = Forward, y = Right, z = Down)
    yaw          : 0 = facing North, positive clockwise; yawspeed positive clockwise
    quaternions  : [w, x, y, z], rotating body FRD -> world NED

Gazebo world frame is ENU, so ENU positions here match Gazebo ground truth
up to the PX4 home/origin offset.
"""
import numpy as np

# ENU <-> NED is a fixed axis permutation: (E, N, U) -> (N, E, D)
_T_ENU_NED = np.array([[0.0, 1.0, 0.0],
                       [1.0, 0.0, 0.0],
                       [0.0, 0.0, -1.0]])  # involution: its own inverse
# FLU <-> FRD flips y and z
_F_FLU_FRD = np.diag([1.0, -1.0, -1.0])


def ned_to_enu(v):
    """World vector NED -> ENU (positions, velocities)."""
    v = np.asarray(v, dtype=np.float64)
    return np.array([v[1], v[0], -v[2]])


def enu_to_ned(v):
    """World vector ENU -> NED. Same permutation as ned_to_enu."""
    return ned_to_enu(v)


def frd_to_flu(v):
    """Body vector FRD -> FLU (body velocities, angular rates)."""
    v = np.asarray(v, dtype=np.float64)
    return np.array([v[0], -v[1], -v[2]])


def flu_to_frd(v):
    return frd_to_flu(v)


def wrap_pi(a):
    return (a + np.pi) % (2.0 * np.pi) - np.pi


def yaw_ned_to_enu(yaw_ned):
    return wrap_pi(np.pi / 2.0 - yaw_ned)


def yaw_enu_to_ned(yaw_enu):
    return wrap_pi(np.pi / 2.0 - yaw_enu)


def yaw_rate_enu_to_ned(rate_enu):
    """CCW-positive (ENU) yaw rate -> CW-positive (NED) yawspeed."""
    return -rate_enu


def quat_to_rot(q):
    """[w, x, y, z] -> 3x3 rotation matrix."""
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def rot_to_quat(r):
    """3x3 rotation matrix -> [w, x, y, z] with w >= 0."""
    t = np.trace(r)
    if t > 0:
        s = 2.0 * np.sqrt(t + 1.0)
        q = [0.25 * s, (r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s]
    else:
        i = int(np.argmax(np.diag(r)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2.0 * np.sqrt(1.0 + r[i, i] - r[j, j] - r[k, k])
        q = [0.0, 0.0, 0.0, 0.0]
        q[0] = (r[k, j] - r[j, k]) / s
        q[1 + i] = 0.25 * s
        q[1 + j] = (r[j, i] + r[i, j]) / s
        q[1 + k] = (r[k, i] + r[i, k]) / s
    q = np.array(q)
    return q if q[0] >= 0 else -q


def quat_ned_frd_to_enu_flu(q_ned_frd):
    """PX4 attitude (FRD->NED) -> benchmark attitude (FLU->ENU), [w, x, y, z]."""
    r = _T_ENU_NED @ quat_to_rot(q_ned_frd) @ _F_FLU_FRD
    return rot_to_quat(r)


def yaw_from_quat_enu_flu(q):
    w, x, y, z = q
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def body_flu_to_world_enu(v_flu, yaw_enu):
    """Rotate a body-frame (FLU) horizontal command into ENU using yaw only.

    Used for body-frame velocity commands: the z component (Up) is unchanged.
    """
    c, s = np.cos(yaw_enu), np.sin(yaw_enu)
    vx, vy, vz = v_flu
    return np.array([c * vx - s * vy, s * vx + c * vy, vz])


def _self_test():
    rng = np.random.default_rng(0)
    # Permutations are involutions.
    for _ in range(100):
        v = rng.normal(size=3)
        assert np.allclose(enu_to_ned(ned_to_enu(v)), v)
        assert np.allclose(flu_to_frd(frd_to_flu(v)), v)
    # Known cases: East in ENU is +y in NED; Up is -z (Down).
    assert np.allclose(enu_to_ned([1, 0, 0]), [0, 1, 0])
    assert np.allclose(enu_to_ned([0, 1, 0]), [1, 0, 0])
    assert np.allclose(enu_to_ned([0, 0, 1]), [0, 0, -1])
    # Yaw: facing North is 0 in NED, +pi/2 in ENU; facing East is pi/2 NED, 0 ENU.
    assert np.isclose(yaw_ned_to_enu(0.0), np.pi / 2)
    assert np.isclose(yaw_ned_to_enu(np.pi / 2), 0.0)
    for _ in range(100):
        a = rng.uniform(-np.pi, np.pi)
        assert np.isclose(wrap_pi(yaw_enu_to_ned(yaw_ned_to_enu(a)) - a), 0.0)
    # Quaternion: level vehicle with NED yaw psi -> ENU yaw pi/2 - psi, still level.
    for _ in range(100):
        psi = rng.uniform(-np.pi, np.pi)
        q_ned = np.array([np.cos(psi / 2), 0, 0, np.sin(psi / 2)])
        q_enu = quat_ned_frd_to_enu_flu(q_ned)
        assert np.isclose(wrap_pi(yaw_from_quat_enu_flu(q_enu) - yaw_ned_to_enu(psi)), 0.0, atol=1e-9)
        assert np.isclose(abs(q_enu[1]) + abs(q_enu[2]), 0.0, atol=1e-9)  # no roll/pitch
    # Random attitudes: the converted rotation must map FLU body axes consistently.
    for _ in range(100):
        q = rng.normal(size=4); q /= np.linalg.norm(q)
        r_ned = quat_to_rot(q)
        r_enu = quat_to_rot(quat_ned_frd_to_enu_flu(q))
        v_flu = rng.normal(size=3)
        assert np.allclose(r_enu @ v_flu, ned_to_enu(r_ned @ flu_to_frd(v_flu)))
    # Body forward at ENU yaw 90 deg (facing North) is world +y.
    assert np.allclose(body_flu_to_world_enu([1, 0, 0], np.pi / 2), [0, 1, 0])
    print("frames self-test: OK")


if __name__ == "__main__":
    _self_test()
