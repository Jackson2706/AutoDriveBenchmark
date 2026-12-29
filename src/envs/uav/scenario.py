"""Seeded X500 goal-navigation scenarios (pure numpy; independent of the simulator).

A scenario is a function of (seed, scenario config) only, so it is bit-identical across
runs, machines and observation tracks. Coordinates: benchmark world frame = Gazebo ENU,
metres; z is height above the ground plane.
"""
from dataclasses import asdict, dataclass, field

import numpy as np

from src.envs.uav import obstacles as O

# Version 2 (Milestone 7 closeout): moving-obstacle sweep checks use exact sweep geometry
# (src/envs/uav/sweep_geometry.py) over `moving_obstacles.sweep_horizon_s` = 60 s, the full 600-step
# episode. Version 1 sampled the sweeps over 50 s and compared moving-moving pairs on every 4th sample
# only, which accepted gaps below `min_gap` (7 scenarios) and ignored 50-60 s (4 overlapping layouts).
# The random streams are unchanged (RNG_STREAM), so only scenarios that v1 accepted but v2 rejects get a
# new layout. Version 1 stays selectable for reproducing earlier results: scenario `generator_version: 1`
# (source snapshot and manifests: results/closeout/).
GENERATOR_VERSION = 2
SUPPORTED_VERSIONS = (1, 2)
RNG_STREAM = 1          # random-stream key shared by v1 and v2 (do not change: all scenarios would change)

DEFAULTS = {
    "generator_version": GENERATOR_VERSION,
    "arena_size": [30.0, 30.0],     # horizontal extent [m], centred on the world origin
    "spawn_margin": 3.0,            # keep start/goal this far inside the arena edges [m]
    "altitude_range": [1.0, 5.0],   # goal altitude band [m]
    "hover_altitude": 2.5,          # episode start altitude [m]
    "min_goal_distance": 5.0,       # minimum start-goal 3D distance [m]
    # Obstacles (Milestone 4). Count 0 = X500Goal0 (scenarios identical to Milestone 3).
    "static_obstacles": {
        "count": 0,
        "cylinder_fraction": 0.5,
        "cylinder_radius": [0.3, 0.8],
        "box_size": [0.6, 2.0],         # side length range [m]
        "height": [3.0, 6.0],
        "min_gap": 2.0,                 # surface-to-surface gap between obstacles [m]
        "corridor_fraction": 0.0,       # share placed near the start-goal segment (makes them relevant)
        "corridor_width": 2.0,          # max lateral offset from the segment [m]
    },
    "moving_obstacles": {
        "count": 0,
        "patterns": ["linear", "pingpong", "circle"],
        "radius": [0.3, 0.5],
        "height": 6.0,
        "speed": [0.3, 1.0],            # [m/s]
        "path_length": [4.0, 10.0],     # linear / pingpong [m]
        "circle_radius": [1.5, 3.5],
        "min_gap": 0.5,                 # sweep-to-obstacle gap [m] (sweep vs static footprints and other sweeps)
        "sweep_horizon_s": 60.0,        # v2: window of all sweep checks = 600 steps x 0.1 s (v1: feasibility horizon_s)
        "corridor_fraction": 0.0,       # share whose path crosses the start-goal segment
    },
    "start_clearance": 2.0,             # obstacle footprint (incl. moving sweep) to start xy [m]
    "goal_clearance": 1.5,              # ... to goal xy [m]
    "feasibility": {"horizon_s": 50.0, "uav_radius": 0.4, "margin": 0.25, "res": 0.25, "dt": 0.25},
    "max_attempts": 200,
}


@dataclass(frozen=True)
class Scenario:
    seed: int
    start: tuple
    start_yaw: float
    goal: tuple
    version: int = GENERATOR_VERSION      # generator version that produced the scenario
    static_obstacles: tuple = ()         # tuple of obstacle dicts (src/envs/uav/obstacles.py)
    moving_obstacles: tuple = ()
    feasibility: dict = field(default_factory=dict)   # planner results / generation attempts

    def to_dict(self):
        return asdict(self)


def scenario_config(cfg=None):
    out = dict(DEFAULTS)
    for k, v in (cfg or {}).items():
        out[k] = {**DEFAULTS[k], **v} if isinstance(DEFAULTS.get(k), dict) else v
    return out


def generate(seed, cfg=None):
    c = scenario_config(cfg)
    if not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError(f"scenario seed must be a non-negative integer, got {seed!r}")
    ver = c["generator_version"]
    if ver not in SUPPORTED_VERSIONS:
        raise ValueError(f"unsupported scenario generator_version {ver!r} (supported: {SUPPORTED_VERSIONS})")
    rng = np.random.default_rng([RNG_STREAM, int(seed)])
    hx, hy = c["arena_size"][0] / 2 - c["spawn_margin"], c["arena_size"][1] / 2 - c["spawn_margin"]
    z0, z1 = c["altitude_range"]
    if hx <= 0 or hy <= 0 or not (z0 <= c["hover_altitude"] <= z1):
        raise ValueError(f"inconsistent scenario config: {c}")
    start_xy = rng.uniform([-hx, -hy], [hx, hy])
    start = np.array([start_xy[0], start_xy[1], c["hover_altitude"]])
    start_yaw = float(rng.uniform(-np.pi, np.pi))
    for _ in range(1000):                      # deterministic rejection sampling
        goal = np.array([*rng.uniform([-hx, -hy], [hx, hy]), rng.uniform(z0, z1)])
        if np.linalg.norm(goal - start) >= c["min_goal_distance"]:
            break
    else:
        raise RuntimeError(f"no feasible goal for seed {seed} with config {c}")
    r = lambda v: tuple(round(float(x), 6) for x in v)   # noqa: E731
    start, goal = r(start), r(goal)
    st, mv = c["static_obstacles"], c["moving_obstacles"]
    if st["count"] == 0 and mv["count"] == 0:
        return Scenario(int(seed), start, round(start_yaw, 6), goal, version=ver)   # X500Goal0: unchanged from M3
    static, moving, feas = _obstacles(seed, start, goal, c)
    return Scenario(int(seed), start, round(start_yaw, 6), goal, version=ver, static_obstacles=static,
                    moving_obstacles=moving, feasibility=feas)


def _rnd(x):
    return round(float(x), 6)


def _corridor_point(rng, start, goal, lo=0.2, hi=0.8, lateral=0.0):
    a, b = np.asarray(start[:2], float), np.asarray(goal[:2], float)
    d = b - a
    n = np.array([-d[1], d[0]]) / max(np.linalg.norm(d), 1e-9)
    return a + rng.uniform(lo, hi) * d + rng.uniform(-lateral, lateral) * n, d / max(np.linalg.norm(d), 1e-9), n


def _sample_static(rng, i, c, hx, hy, start, goal):
    st = c["static_obstacles"]
    h = _rnd(rng.uniform(*st["height"]))
    if rng.uniform() < st["corridor_fraction"]:
        p, _, _ = _corridor_point(rng, start, goal, lateral=st["corridor_width"])
        pos = [_rnd(v) for v in np.clip(p, [-hx, -hy], [hx, hy])]
    else:
        pos = [_rnd(v) for v in rng.uniform([-hx, -hy], [hx, hy])]
    if rng.uniform() < st["cylinder_fraction"]:
        return {"name": f"sobs{i}", "kind": "cylinder", "pos": pos, "radius": _rnd(rng.uniform(*st["cylinder_radius"])), "height": h}
    return {"name": f"sobs{i}", "kind": "box", "pos": pos, "size": [_rnd(v) for v in rng.uniform(*st["box_size"], size=2)],
            "height": h, "yaw": _rnd(rng.uniform(-np.pi, np.pi))}


def _sample_moving(rng, i, c, hx, hy, start, goal):
    mv = c["moving_obstacles"]
    pattern = mv["patterns"][int(rng.integers(len(mv["patterns"])))]
    ob = {"name": f"dobs{i}", "kind": "cylinder", "radius": _rnd(rng.uniform(*mv["radius"])), "height": float(mv["height"])}
    speed = _rnd(rng.uniform(*mv["speed"]))
    crossing = rng.uniform() < mv["corridor_fraction"]
    if pattern == "circle":
        R = _rnd(rng.uniform(*mv["circle_radius"]))
        if crossing:                                   # circle intersects the start-goal segment
            p, _, n = _corridor_point(rng, start, goal, 0.3, 0.7)
            ctr = np.clip(p + rng.uniform(-0.8, 0.8) * R * n, [-hx + R, -hy + R], [hx - R, hy - R])
            center = [_rnd(v) for v in ctr]
        else:
            center = [_rnd(v) for v in rng.uniform([-hx + R, -hy + R], [hx - R, hy - R])]
        ob["motion"] = {"pattern": "circle", "center": center, "radius": R, "omega": _rnd(speed / R * rng.choice([-1, 1])),
                        "phase": _rnd(rng.uniform(-np.pi, np.pi))}
    else:
        L = rng.uniform(*mv["path_length"])
        if crossing:                                   # path crosses the segment (roughly perpendicular)
            p, d, n = _corridor_point(rng, start, goal, 0.3, 0.7)
            ang = np.arctan2(n[1], n[0]) + rng.uniform(-0.5, 0.5)
            u = np.array([np.cos(ang), np.sin(ang)])
            frac = rng.uniform(0.3, 0.7)
            a = np.clip(p - frac * L * u, [-hx, -hy], [hx, hy])
            b = np.clip(p + (1 - frac) * L * u, [-hx, -hy], [hx, hy])
        else:
            a = rng.uniform([-hx, -hy], [hx, hy])
            ang = rng.uniform(-np.pi, np.pi)
            b = np.clip(a + L * np.array([np.cos(ang), np.sin(ang)]), [-hx, -hy], [hx, hy])
        ob["motion"] = {"pattern": pattern, "a": [_rnd(v) for v in a], "b": [_rnd(v) for v in b], "speed": speed}
        if pattern == "pingpong":
            ob["motion"]["phase"] = _rnd(rng.uniform(0, 1))
    return ob


def _obstacles(seed, start, goal, c):
    """Deterministic rejection sampling of obstacles (own RNG stream; start/goal untouched)."""
    from src.envs.uav import planner     # local import keeps Goal0 generation dependency-free
    st, mv, fz = c["static_obstacles"], c["moving_obstacles"], c["feasibility"]
    hx, hy = c["arena_size"][0] / 2 - c["spawn_margin"], c["arena_size"][1] / 2 - c["spawn_margin"]
    v2 = c["generator_version"] >= 2
    sweep_t = mv["sweep_horizon_s"] if v2 else fz["horizon_s"]
    reasons = {}
    for attempt in range(c["max_attempts"]):
        rng = np.random.default_rng([RNG_STREAM, int(seed), 7, attempt])
        static, moving, ok = [], [], True
        for i in range(st["count"]):
            for _ in range(100):
                ob = _sample_static(rng, i, c, hx, hy, start, goal)
                if (O.footprint_distance(start[:2], ob) >= c["start_clearance"]
                        and O.footprint_distance(goal[:2], ob) >= c["goal_clearance"]
                        and all(_gap(ob, o) >= st["min_gap"] for o in static)):
                    static.append(ob)
                    break
            else:
                ok = False
                reasons["static placement"] = reasons.get("static placement", 0) + 1
                break
        if not ok:
            continue
        for i in range(mv["count"]):
            for _ in range(100):
                ob = _sample_moving(rng, i, c, hx, hy, start, goal)
                if v2:
                    if _moving_ok_v2(ob, static, moving, start, goal, c, sweep_t):
                        moving.append(ob)
                        break
                    continue
                pts = O.sweep_points(ob, sweep_t)                     # v1 (legacy, sampled) checks
                if (_sweep_dist(pts, start[:2]) - ob["radius"] >= c["start_clearance"]
                        and _sweep_dist(pts, goal[:2]) - ob["radius"] >= c["goal_clearance"]
                        and all(min(O.footprint_distance(p, s_) for p in pts[::4]) - ob["radius"] >= mv["min_gap"] for s_ in static)
                        and all(_sweeps_gap(pts, ob, o) >= mv["min_gap"] for o in moving)):
                    moving.append(ob)
                    break
            else:
                ok = False
                reasons["moving placement"] = reasons.get("moving placement", 0) + 1
                break
        if not ok:
            continue
        args = dict(arena_size=c["arena_size"], horizon_s=fz["horizon_s"], uav_radius=fz["uav_radius"],
                    margin=fz["margin"], res=fz["res"], dt=fz["dt"])
        static_plan = planner.plan(start, goal, static, [], **args)
        if not static_plan["feasible"]:
            reasons["static infeasible"] = reasons.get("static infeasible", 0) + 1
            continue
        st_plan = planner.plan(start, goal, static, moving, **args) if moving else static_plan
        if not st_plan["feasible"]:
            reasons["space-time infeasible"] = reasons.get("space-time infeasible", 0) + 1
            continue
        feas = {"attempts": attempt + 1, "rejections": reasons, "static_feasible": True,
                "static_arrival_s": static_plan["arrival_s"], "spacetime_feasible": True,
                "spacetime_arrival_s": st_plan["arrival_s"], "planner": dict(fz)}
        return tuple(static), tuple(moving), feas
    raise RuntimeError(f"seed {seed}: no feasible obstacle layout in {c['max_attempts']} attempts ({reasons})")


def _moving_ok_v2(ob, static, moving, start, goal, c, horizon):
    """v2 placement rule: exact sweep geometry (lower bounds, never optimistic) over `horizon`."""
    from src.envs.uav import sweep_geometry as G
    mv, seg = c["moving_obstacles"], G.sweep_segments(ob, horizon)
    return (G.point_distance(seg, start[:2]) - ob["radius"] >= c["start_clearance"]
            and G.point_distance(seg, goal[:2]) - ob["radius"] >= c["goal_clearance"]
            and all(G.static_gap(seg, ob, s_) >= mv["min_gap"] for s_ in static)
            and all(G.sweeps_gap(seg, ob, G.sweep_segments(o, horizon), o) >= mv["min_gap"] for o in moving))


def _gap(a, b):
    """Conservative surface gap between two static footprints (bounding circles)."""
    ra = a["radius"] if a["kind"] == "cylinder" else float(np.hypot(*a["size"])) / 2
    rb = b["radius"] if b["kind"] == "cylinder" else float(np.hypot(*b["size"])) / 2
    return float(np.linalg.norm(np.subtract(a["pos"], b["pos"]))) - ra - rb


def _sweep_dist(pts, xy):
    return float(np.min(np.linalg.norm(pts - np.asarray(xy, float), axis=1)))


def _sweeps_gap(pts, ob, other):
    """v1 (legacy) moving-moving check: compares against every 4th sample of `other` only."""
    q = O.sweep_points(other, len(pts) * 0.05)
    d = np.min(np.linalg.norm(pts[:, None, :] - q[None, ::4, :], axis=2))
    return float(d) - ob["radius"] - other["radius"]


def check_in_split(seed, split):
    start, count = int(split["start_seed"]), int(split["num_scenarios"])
    if not start <= seed < start + count:
        raise ValueError(f"seed {seed} outside scenario split [{start}, {start + count - 1}]")
