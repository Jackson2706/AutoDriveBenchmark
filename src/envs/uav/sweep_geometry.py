"""Exact horizontal geometry of moving-obstacle sweeps (scenario generator v2, closeout of Milestone 7).

A sweep is the set of footprint centres an obstacle visits over [0, T]. It is built analytically from
the motion parameters (src/envs/uav/obstacles.py: position_at), not from time samples:
  * linear   -> one segment from a to the point reached at T (the obstacle stops at b);
  * pingpong -> one segment covering the visited interval [u_min, u_max] of the path, turning points
                included (sampling at 0.05 s could miss up to 2.5 cm of each end);
  * circle   -> the visited arc (or the full circle), represented by chords plus a sagitta bound
                ARC_TOL: every point of the true arc is within ARC_TOL of the chord polyline.

Every distance returned is a LOWER bound on the true distance with error <= ARC_TOL (exact for
segments), so a check `distance >= gap` is never optimistic. Generator v1 used samples at 0.05 s, and
for moving-moving pairs only every 4th sample of the other sweep (0.2 s), which could overestimate the
gap by several centimetres (Milestone 7 report, section 4).
"""
import numpy as np

from src.envs.uav import obstacles as O

ARC_TOL = 1e-4   # [m] max distance from a true arc point to its chord polyline


def sweep_segments(ob, horizon):
    """(N, 2, 2) array of segments whose union covers the sweep over [0, horizon], and the bound
    by which the true sweep may lie outside that union [m]."""
    m = ob["motion"]
    T = max(float(horizon), 0.0)
    if m["pattern"] in ("linear", "pingpong"):
        a, b = np.asarray(m["a"], float), np.asarray(m["b"], float)
        L = float(np.linalg.norm(b - a))
        if L < 1e-9:
            return np.array([[a, a]]), 0.0
        s = m["speed"] * T / L                          # path fraction travelled in [0, T]
        if m["pattern"] == "linear":
            lo, hi = 0.0, min(s, 1.0)
        else:
            tri = lambda x: x % 2.0 if x % 2.0 <= 1.0 else 2.0 - x % 2.0   # noqa: E731  (as position_at)
            u0 = 2.0 * m.get("phase", 0.0) % 2.0        # triangle-wave argument at t = 0
            if s >= 2.0:
                lo, hi = 0.0, 1.0
            else:                                       # arguments visited: [u0, u0 + s]; turning points
                us = [tri(u0), tri(u0 + s)] + [1.0 if k % 2 else 0.0 for k in (1, 2, 3) if u0 < k < u0 + s]
                lo, hi = min(us), max(us)
        return np.array([[a + lo * (b - a), a + hi * (b - a)]]), 0.0
    if m["pattern"] == "circle":
        R, c = float(m["radius"]), np.asarray(m["center"], float)
        span = min(abs(m["omega"]) * T, 2.0 * np.pi)
        dth = 2.0 * np.arccos(max(1.0 - ARC_TOL / max(R, 1e-9), -1.0))   # chord angle for sagitta ARC_TOL
        n = max(int(np.ceil(span / dth)), 1)
        th = m["phase"] + np.sign(m["omega"]) * np.linspace(0.0, span, n + 1)
        p = c + R * np.stack([np.cos(th), np.sin(th)], axis=1)
        return np.stack([p[:-1], p[1:]], axis=1), ARC_TOL
    raise ValueError(f"unknown motion pattern {m['pattern']!r}")


def _seg_seg(P, Q):
    """Minimum distance between every segment in P (N,2,2) and every segment in Q (M,2,2)."""
    p0, p1 = P[:, None, 0, :], P[:, None, 1, :]
    q0, q1 = Q[None, :, 0, :], Q[None, :, 1, :]
    d = np.minimum.reduce([_pt_seg(p0, q0, q1), _pt_seg(p1, q0, q1), _pt_seg(q0, p0, p1), _pt_seg(q1, p0, p1)])
    # proper intersections have distance 0 (endpoint distances above miss crossings)
    u, v, w = p1 - p0, q1 - q0, q0 - p0
    den = u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (w[..., 0] * v[..., 1] - w[..., 1] * v[..., 0]) / den
        s = (w[..., 0] * u[..., 1] - w[..., 1] * u[..., 0]) / den
    cross = (np.abs(den) > 1e-12) & (t >= 0) & (t <= 1) & (s >= 0) & (s <= 1)
    return float(np.min(np.where(cross, 0.0, d)))


def _pt_seg(x, a, b):
    ab = b - a
    L2 = np.sum(ab * ab, axis=-1)
    t = np.clip(np.sum((x - a) * ab, axis=-1) / np.where(L2 > 0, L2, 1.0), 0.0, 1.0)
    return np.linalg.norm(x - (a + t[..., None] * ab), axis=-1)


def point_distance(segs, xy):
    """Lower bound on the distance from point xy to the sweep centre line."""
    S, tol = segs
    return float(np.min(_pt_seg(np.asarray(xy, float)[None, :], S[:, 0], S[:, 1]))) - tol


def sweeps_gap(segs_a, ob_a, segs_b, ob_b):
    """Lower bound on the footprint surface gap between two moving-obstacle sweeps (time-independent)."""
    return _seg_seg(segs_a[0], segs_b[0]) - segs_a[1] - segs_b[1] - ob_a["radius"] - ob_b["radius"]


def _box_edges(ob):
    c, (sx, sy), yaw = np.asarray(ob["pos"], float), ob["size"], ob["yaw"]
    R = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    k = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * np.array([sx, sy]) / 2
    v = c + k @ R.T
    return np.stack([v, np.roll(v, -1, axis=0)], axis=1)


def static_gap(segs, ob, st):
    """Lower bound on the surface gap between a moving-obstacle sweep and a static footprint
    (<= 0 if they overlap)."""
    S, tol = segs
    if st["kind"] == "cylinder":
        return point_distance(segs, st["pos"]) - st["radius"] - ob["radius"]
    E = _box_edges(st)
    d = _seg_seg(S, E)
    if d == 0.0 or O.footprint_distance(S[0, 0], st) <= 0.0:      # crosses an edge or lies inside the box:
        return -min(st["size"]) / 2 - tol - ob["radius"]           # deepest possible penetration (lower bound)
    return d - tol - ob["radius"]
