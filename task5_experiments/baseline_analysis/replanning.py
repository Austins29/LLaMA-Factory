"""Task 5 intervention for the repaired Task 1 routes. No generator defaults change."""
from collections import deque
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "navgen"))
import constants as C
import nav_graph as G
from simenv import goal_visible, pose_of
from episode_gen import save_episode


def replan(nodes, adj, start, target, goal_position):
    """Prefer the original destination, otherwise try reachable in-range nodes.

    The final visibility and distance checks remain with the generator.
    """
    path = G.bfs(nodes, adj, start, target)
    if path is not None:
        return path
    # A wall may isolate the single nearest node. Rank only this component.
    reachable = {start}
    queue = deque([start])
    while queue:
        for nxt in adj[queue.popleft()]:
            if nxt not in reachable:
                reachable.add(nxt)
                queue.append(nxt)

    def dist2(key):
        return (key[0]-goal_position["x"])**2 + (key[1]-goal_position["z"])**2

    best = min(reachable, key=lambda k: (dist2(k), k))
    if dist2(best) <= C.SUCCESS_DIST ** 2:
        return G.bfs(nodes, adj, start, best)
    return None


def replay(env, path, start_pose, goal, rng, *, mode="replan", max_replans=3, failures=None, exact_target_only=False):
    """Walk the node path, then turn to face the goal.

    Returns (actions, frames, teleports, aligned) or None.

    The final alignment matters: arriving at the nearest reachable node with the
    heading the agent happened to walk in with left the goal out of frame 64% of
    the time, which makes the trailing Done label unlearnable. Standing still and
    turning until the goal is in view fixes that without changing the path.
    """
    if mode not in ("replan", "teleport"):
        raise ValueError("Unknown collision mode")
    ev = env.teleport(start_pose)
    if not ev.metadata["lastActionSuccess"]:
        return None

    frame, pose = env.capture(ev)
    frames = [(frame, pose)]
    actions = []
    teleports = 0
    yaw = int(round(pose["yaw"])) % 360
    y = start_pose["y"]

    def do(action):
        nonlocal ev, yaw
        ev = env.step(action)
        actions.append(action)
        frames.append(env.capture(ev))
        if action != C.MOVE:
            yaw = int(round(pose_of(ev)["yaw"])) % 360

    # Work on an episode-local copy. A blocked edge must not alter later episodes.
    remaining = list(path)
    graph = None
    replans = 0
    while len(remaining) > 1:
        a, b = remaining[:2]
        remaining.pop(0)
        target = G.yaw_between(a, b)
        for r in G.turn_actions(yaw, target, rng):
            do(r)
            if not ev.metadata["lastActionSuccess"]:
                return None

        ev = env.step(C.MOVE)
        if not ev.metadata["lastActionSuccess"]:
            actual = pose_of(ev)
            if failures is not None:
                failures.append({"before_label": len(actions), "pose": actual, "edge": [a, b],
                                 "action": C.MOVE, "error": ev.metadata.get("errorMessage", ""),
                                 "mode": mode})
            if mode == "replan":
                if replans >= max_replans:
                    return None
                replans += 1
                nodes, adjacency = env.graph()
                if graph is None:
                    graph = {key: list(neighbors) for key, neighbors in adjacency.items()}
                here = G.nearest_node(nodes, actual["x"], actual["z"])
                if math.hypot(here[0]-actual["x"], here[1]-actual["z"]) > 0.01:
                    return None
                if b in graph[a]:
                    graph[a].remove(b)
                if exact_target_only:
                    remaining = G.bfs(nodes, graph, here, path[-1])
                else:
                    remaining = replan(nodes, graph, here, path[-1], goal["position"])
                if remaining is None:
                    return None
                yaw = int(round(actual["yaw"])) % 360
                # Keep the failed observation but supervise its corrective action.
                frames[-1] = env.capture(ev)
                continue
            # Legacy comparison only.
            teleports += 1
            ev = env.teleport({"x": b[0], "y": y, "z": b[1],
                               "yaw": target, "horizon": C.HORIZON})
            if not ev.metadata["lastActionSuccess"]:
                return None
            yaw = target
        actions.append(C.MOVE)
        frames.append(env.capture(ev))

    # --- final alignment: face the goal -------------------------------------
    agent = ev.metadata["agent"]["position"]
    dx = goal["position"]["x"] - agent["x"]
    dz = goal["position"]["z"] - agent["z"]
    facing = int(round(math.degrees(math.atan2(dx, dz)) / 90.0) * 90) % 360

    aligned = False
    for cand in (facing, (facing + 90) % 360, (facing - 90) % 360, (facing + 180) % 360):
        if yaw != cand:
            for r in G.turn_actions(yaw, cand, rng):
                do(r)
                if not ev.metadata["lastActionSuccess"]:
                    return None
        if goal_visible(env.controller.last_event, goal["objectId"]):
            aligned = True
            break

    return actions, frames, teleports, aligned
