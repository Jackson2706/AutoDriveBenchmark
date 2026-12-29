"""Analytic LiDAR model for VALIDATION ONLY (Milestone 5). Uses simulator ground truth.

Casts the benchmark LiDAR's rays (same angles and order as observations.LidarObservation) against
the ground plane (z = 0) and the scenario obstacles (vertical cylinders / yawed boxes, as spawned by
obstacles.sdf), from the true sensor pose. Comparing these expected ranges with the measured
frames checks ray ordering, mounting, obstacle placement, moving-obstacle timing and sensor
synchronisation. Never used to build an agent observation.
"""
import numpy as np

from src.envs.uav import obstacles as O

SENSOR_OFFSET_Z = 0.54     # model origin -> LiDAR: x500 base_link (0.24) + mast (sensor_model.MAST_Z = 0.30)


def quat_to_R(q):
    w, x, y, z = (float(v) for v in q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def ray_directions(lidar_cfg, d_el=0.0, d_az=0.0):
    """Body-frame unit vectors, shape (nv, nh, 3): rows bottom->top, columns front-first CCW.
    d_el / d_az [rad] perturb every ray (used to bound angular uncertainty)."""
    nh, nv = int(lidar_cfg["horizontal_samples"]), int(lidar_cfg["vertical_samples"])
    az = np.arange(nh) * 2 * np.pi / nh + d_az
    el = (np.radians(np.linspace(lidar_cfg["vertical_min_deg"], lidar_cfg["vertical_max_deg"], nv)) if nv > 1
          else np.zeros(1)) + d_el
    A, E = np.meshgrid(az, el)
    return np.stack([np.cos(E) * np.cos(A), np.cos(E) * np.sin(A), np.sin(E)], axis=-1)


def _hit_cylinder(o, d, c, r, z0, z1):
    t_best = np.full(d.shape[0], np.inf)
    ox, oy = o[0] - c[0], o[1] - c[1]
    a = d[:, 0] ** 2 + d[:, 1] ** 2
    b = 2 * (ox * d[:, 0] + oy * d[:, 1])
    cc = ox * ox + oy * oy - r * r
    disc = b * b - 4 * a * cc
    ok = (disc >= 0) & (a > 1e-12)
    sq = np.sqrt(np.where(ok, disc, 0))
    for t in ((-b - sq) / (2 * np.where(a > 1e-12, a, 1)), (-b + sq) / (2 * np.where(a > 1e-12, a, 1))):
        z = o[2] + t * d[:, 2]
        good = ok & (t > 0) & (z >= z0) & (z <= z1)
        t_best = np.where(good & (t < t_best), t, t_best)
    for zc in (z0, z1):                                    # caps
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (zc - o[2]) / d[:, 2]
        px, py = ox + t * d[:, 0], oy + t * d[:, 1]
        good = (t > 0) & (px * px + py * py <= r * r)
        t_best = np.where(good & (t < t_best), t, t_best)
    return t_best


def _hit_box(o, d, c, size, yaw, z0, z1):
    cy, sy = np.cos(-yaw), np.sin(-yaw)
    rel = np.array([o[0] - c[0], o[1] - c[1]])
    lo_ = np.array([cy * rel[0] - sy * rel[1], sy * rel[0] + cy * rel[1], o[2]])
    ld = np.stack([cy * d[:, 0] - sy * d[:, 1], sy * d[:, 0] + cy * d[:, 1], d[:, 2]], axis=1)
    bmin = np.array([-size[0] / 2, -size[1] / 2, z0])
    bmax = np.array([size[0] / 2, size[1] / 2, z1])
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = (bmin - lo_) / ld
        t2 = (bmax - lo_) / ld
    tmin = np.nanmax(np.minimum(t1, t2), axis=1)
    tmax = np.nanmin(np.maximum(t1, t2), axis=1)
    hit = (tmax >= tmin) & (tmax > 0)
    return np.where(hit, np.where(tmin > 0, tmin, tmax), np.inf)


def expected_ranges(truth_pos, truth_q, lidar_cfg, static_obs, moving_obs, moving_xy, d_el=0.0, d_az=0.0):
    """Expected ranges (nv, nh) [m]; inf = no return within [min_range, max_range].
    moving_xy: {obstacle base name or spawned name: (x, y)} at the frame's time."""
    R = quat_to_R(truth_q)
    o = np.asarray(truth_pos, float) + R @ np.array([0.0, 0.0, SENSOR_OFFSET_Z])
    dirs = ray_directions(lidar_cfg, d_el, d_az)
    shape = dirs.shape[:2]
    d = (dirs.reshape(-1, 3)) @ R.T
    t = np.full(d.shape[0], np.inf)
    with np.errstate(divide="ignore", invalid="ignore"):
        tg = -o[2] / d[:, 2]
    t = np.where((d[:, 2] < 0) & (tg > 0), tg, t)
    for ob in static_obs:
        if ob["kind"] == "cylinder":
            t = np.minimum(t, _hit_cylinder(o, d, ob["pos"], ob["radius"], 0.0, ob["height"]))
        else:
            t = np.minimum(t, _hit_box(o, d, ob["pos"], ob["size"], ob.get("yaw", 0.0), 0.0, ob["height"]))
    for ob in moving_obs:
        xy = None
        for k, v in moving_xy.items():
            if k == ob["name"] or k.startswith(ob["name"] + "_e"):
                xy = v
        if xy is None:
            continue
        t = np.minimum(t, _hit_cylinder(o, d, xy, ob["radius"], O.MOVING_LIFT, O.MOVING_LIFT + ob["height"]))
    t[(t < lidar_cfg["min_range"]) | (t > lidar_cfg["max_range"])] = np.inf
    return t.reshape(shape)


def compare(measured, expected, abs_tol=0.15, rel_tol=0.03):
    """Per-ray agreement: both no-return, or |difference| <= max(abs_tol, rel_tol * range)."""
    m, e = np.asarray(measured, float), np.asarray(expected, float)
    both_inf = ~np.isfinite(m) & ~np.isfinite(e)
    diff = np.abs(np.where(np.isfinite(m), m, 1e9) - np.where(np.isfinite(e), e, 1e9))
    tol = np.maximum(abs_tol, rel_tol * np.where(np.isfinite(e), e, 0))
    agree = both_inf | (np.isfinite(m) & np.isfinite(e) & (diff <= tol))
    return agree


ANGLE_TOL = np.radians(0.5)


def expected_variants(truth_pos, truth_q, lidar_cfg, static_obs, moving_obs, moving_xy, angle_tol=ANGLE_TOL):
    """Expected ranges for the nominal rays and rays perturbed by +-angle_tol in elevation and
    azimuth: GPU LiDAR angular discretisation and attitude interpolation make grazing returns
    (long ground hits, obstacle edges/tops) sensitive to fractions of a degree."""
    offs = [(0, 0), (angle_tol, 0), (-angle_tol, 0), (0, angle_tol), (0, -angle_tol)]
    return np.stack([expected_ranges(truth_pos, truth_q, lidar_cfg, static_obs, moving_obs, moving_xy, a, b)
                     for a, b in offs])


def compare_robust(measured, variants, abs_tol=0.15, rel_tol=0.03):
    """A ray agrees if it agrees (compare()) with at least one angular variant, or its range lies
    between the variants' finite ranges."""
    m = np.asarray(measured, float)
    agree = np.zeros(m.shape, bool)
    for e in variants:
        agree |= compare(m, e, abs_tol, rel_tol)
    fin = np.where(np.isfinite(variants), variants, np.nan)
    import warnings
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)          # all-NaN columns = all variants no-return
        lo, hi = np.nanmin(fin, axis=0), np.nanmax(fin, axis=0)
    agree |= np.isfinite(m) & (m >= lo - abs_tol) & (m <= hi + abs_tol)
    # If some perturbed ray has no return, the true return of this ray may lie anywhere between the
    # shortest perturbed return and max range (grazing ground hits near max range).
    any_inf = np.any(~np.isfinite(variants), axis=0)
    agree |= np.isfinite(m) & any_inf & np.isfinite(lo) & (m >= lo - abs_tol)
    return agree
