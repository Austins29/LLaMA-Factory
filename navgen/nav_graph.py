"""Nav graph on ai2thor's reachable grid + shortest-path expert.

The graph nodes are the 0.25 m reachable positions returned by
GetReachablePositions. Edges connect nodes that are exactly one grid step apart
on one axis. BFS on this graph gives the shortest path in grid moves, and each
edge maps to exactly one MoveAhead after aligning the yaw to the edge direction.

Yaw convention in ai2thor: yaw 0 looks towards +z, yaw 90 towards +x.
"""

from collections import deque

import constants as C

# yaw needed to face each grid direction
_DIR_YAW = {
    (0, 1): 0,
    (1, 0): 90,
    (0, -1): 180,
    (-1, 0): 270,
}


def _key(x, z):
    return (round(x, 2), round(z, 2))


def build_graph(positions, grid=C.GRID_SIZE):
    """positions: list of {x,y,z}. Returns (nodes, adj)."""
    nodes = {}
    for p in positions:
        nodes[_key(p["x"], p["z"])] = p

    adj = {k: [] for k in nodes}
    step = round(grid, 2)
    for (x, z) in nodes:
        for (dx, dz) in ((0, step), (step, 0), (0, -step), (-step, 0)):
            k2 = (round(x + dx, 2), round(z + dz, 2))
            if k2 in nodes:
                adj[(x, z)].append(k2)
    return nodes, adj


def nearest_node(nodes, x, z):
    best, best_d = None, float("inf")
    for k in nodes:
        d = (k[0] - x) ** 2 + (k[1] - z) ** 2
        if d < best_d:
            best, best_d = k, d
    return best


def bfs(nodes, adj, start, goal):
    """Shortest node path from start to goal, inclusive. None if unreachable."""
    if start not in nodes or goal not in nodes:
        return None
    if start == goal:
        return [start]
    parent = {start: None}
    queue = deque([start])
    while queue:
        cur = queue.popleft()
        for nxt in adj[cur]:
            if nxt in parent:
                continue
            parent[nxt] = cur
            if nxt == goal:
                path = [nxt]
                while path[-1] != start:
                    path.append(parent[path[-1]])
                return list(reversed(path))
            queue.append(nxt)
    return None


def yaw_between(a, b):
    """Yaw that faces from node a to an adjacent node b (exact, no atan2)."""
    dx = round(b[0] - a[0], 2)
    dz = round(b[1] - a[1], 2)
    step = round(C.GRID_SIZE, 2)
    sign = (int(round(dx / step)), int(round(dz / step)))
    if sign not in _DIR_YAW:
        raise ValueError("nodes %s and %s are not grid neighbours" % (a, b))
    return _DIR_YAW[sign]


def turn_actions(yaw, target, rng=None):
    """Minimal rotation sequence from `yaw` to `target`.

    A 180 degree turn has two equally short solutions; picking one of them at
    random keeps RotateLeft / RotateRight balanced in the label distribution.
    Without this, every 180 turn emits two RotateRight and the dataset learns a
    spurious bias (measured: 12.9% vs 4.7%).
    """
    delta = (target - yaw) % 360
    if delta == 0:
        return []
    if delta == 90:
        return ["RotateRight"]
    if delta == 180:
        if rng is not None and rng.random() < 0.5:
            return ["RotateLeft", "RotateLeft"]
        return ["RotateRight", "RotateRight"]
    if delta == 270:
        return ["RotateLeft"]
    raise ValueError("yaw %s -> %s is not a multiple of 90" % (yaw, target))


def plan_actions(path, start_yaw, rng=None):
    """Node path -> discrete action list (no trailing Done).

    Rotations are inserted only when the heading actually changes, so the
    action list stays as short as possible.
    """
    yaw = int(round(start_yaw)) % 360
    acts = []
    for a, b in zip(path, path[1:]):
        target = yaw_between(a, b)
        acts.extend(turn_actions(yaw, target, rng))
        yaw = target
        acts.append(C.MOVE)
    return acts


def goal_node(nodes, goal_position):
    """The reachable node closest to the goal object (planar distance)."""
    return nearest_node(nodes, goal_position["x"], goal_position["z"])


def path_to_isolation(nodes, adj, start_key, goal_key):
    """Path length in edges, or None. Used for episode filtering and stats."""
    path = bfs(nodes, adj, start_key, goal_key)
    return None if path is None else len(path) - 1
