"""Conservative space-time grid planner (numpy only).

Used for (1) scenario feasibility checks in the generator and (2) the PRIVILEGED reference
controller (it knows every obstacle and every moving-obstacle trajectory). Never used by the
environment to alter agent actions.

Conservative by construction, so "feasible" here implies a collision-free path exists:
  * every obstacle is treated as full height (no flying over);
  * the UAV footprint is inflated by uav_radius + margin;
  * moves are 4-connected, one cell per plan step (cell / dt = 1 m/s by default, half the speed limit);
  * moving obstacles block a cell if they come within the inflated radius at the start, middle
    or end of the plan step (swept occupancy).
Altitude is handled separately: obstacles are vertical extrusions, so the vertical goal
component only adds a minimum time |dz| / v_z.
"""
import numpy as np

from src.envs.uav import obstacles as O


class Grid:
    def __init__(self, arena_size, res):
        self.res = float(res)
        self.half = np.asarray(arena_size, float) / 2
        self.n = (np.round(2 * self.half / self.res)).astype(int)            # cells per axis
        xs = -self.half[0] + (np.arange(self.n[0]) + 0.5) * self.res
        ys = -self.half[1] + (np.arange(self.n[1]) + 0.5) * self.res
        self.X, self.Y = np.meshgrid(xs, ys, indexing="ij")

    def cell(self, xy):
        i = np.clip(((xy[0] + self.half[0]) / self.res).astype(int) if np.ndim(xy[0]) else int((xy[0] + self.half[0]) / self.res), 0, self.n[0] - 1)
        j = np.clip(((xy[1] + self.half[1]) / self.res).astype(int) if np.ndim(xy[1]) else int((xy[1] + self.half[1]) / self.res), 0, self.n[1] - 1)
        return int(i), int(j)

    def center(self, ij):
        return np.array([self.X[ij], self.Y[ij]])

    def footprint_mask(self, ob, inflate, center_xy=None):
        """Cells whose centre lies within `inflate` of the obstacle footprint."""
        if ob["kind"] == "cylinder":
            c = np.asarray(center_xy if center_xy is not None else ob["pos"], float)
            return np.hypot(self.X - c[0], self.Y - c[1]) <= ob["radius"] + inflate
        c = np.asarray(ob["pos"], float)
        cy, sy = np.cos(-ob["yaw"]), np.sin(-ob["yaw"])
        dx, dy = self.X - c[0], self.Y - c[1]
        lx, ly = cy * dx - sy * dy, sy * dx + cy * dy
        qx, qy = np.abs(lx) - ob["size"][0] / 2, np.abs(ly) - ob["size"][1] / 2
        outside = np.hypot(np.maximum(qx, 0), np.maximum(qy, 0))
        inside = np.minimum(np.maximum(qx, qy), 0)
        return outside + inside <= inflate


def _dilate4(m):
    out = m.copy()
    out[1:, :] |= m[:-1, :]
    out[:-1, :] |= m[1:, :]
    out[:, 1:] |= m[:, :-1]
    out[:, :-1] |= m[:, 1:]
    return out


def plan(start, goal, static_obs, moving_obs, arena_size, horizon_s, uav_radius=0.4, margin=0.25,
         res=0.25, dt=0.25, edge_margin=0.5, v_z=1.0):
    """Earliest-arrival space-time search. Returns dict(feasible, arrival_s, path=[(tau, x, y)], reason)."""
    g = Grid(arena_size, res)
    inflate = uav_radius + margin
    free_static = np.ones(g.n, bool)
    for ob in static_obs:
        free_static &= ~g.footprint_mask(ob, inflate)
    edge = edge_margin + uav_radius
    free_static &= (np.abs(g.X) <= g.half[0] - edge) & (np.abs(g.Y) <= g.half[1] - edge)
    s, t = g.cell(start), g.cell(goal)
    if not free_static[s]:
        return {"feasible": False, "reason": "start cell blocked (static)", "path": []}
    if not free_static[t]:
        return {"feasible": False, "reason": "goal cell blocked (static)", "path": []}
    n_layers = int(horizon_s / dt)
    min_arrival = abs(goal[2] - start[2]) / v_z

    def free_at(k):
        f = free_static.copy()
        for ob in moving_obs:
            for tau in (k * dt, (k + 0.5) * dt, (k + 1) * dt):
                f &= ~g.footprint_mask(ob, inflate, O.position_at(ob, tau))
        return f

    layers = []
    reach = np.zeros(g.n, bool)
    reach[s] = True
    if not free_at(0)[s]:
        return {"feasible": False, "reason": "start blocked by a moving obstacle at tau=0", "path": []}
    layers.append(reach)
    arrival = None
    for k in range(n_layers):
        nxt = _dilate4(reach) & free_at(k)          # cells occupiable throughout [k dt, (k+1) dt]
        layers.append(nxt)
        reach = nxt
        if not reach.any():
            return {"feasible": False, "reason": f"no reachable cell left at tau={(k + 1) * dt:.1f}s", "path": []}
        if reach[t] and (k + 1) * dt >= min_arrival:
            arrival = k + 1
            break
    if arrival is None:
        return {"feasible": False, "reason": f"goal not reachable within {horizon_s:.0f}s", "path": []}
    # backtrack: predecessor = same cell (wait) or a 4-neighbour reachable in the previous layer
    path = [t]
    cur = t
    for k in range(arrival, 0, -1):
        prev = layers[k - 1]
        i, j = cur
        for di, dj in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)):
            a, b = i + di, j + dj
            if 0 <= a < g.n[0] and 0 <= b < g.n[1] and prev[a, b]:
                cur = (a, b)
                break
        path.append(cur)
    path.reverse()
    pts = [(k * dt, *g.center(c)) for k, c in enumerate(path)]
    pts[0] = (0.0, float(start[0]), float(start[1]))
    pts.append((arrival * dt + dt, float(goal[0]), float(goal[1])))
    return {"feasible": True, "arrival_s": arrival * dt, "path": [tuple(float(v) for v in p) for p in pts],
            "reason": "ok"}
