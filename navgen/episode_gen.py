"""Generate navigation episodes with a shortest-path expert.

Layout written under --out:

    episodes/{split}/{episode_id}.json   full episode (frames referenced by path)
    frames/{episode_id}/{step:03d}.jpg   observation at each decision point
    episodes.jsonl                       one summary line per kept episode (index)
    rejected.jsonl                       one line per dropped episode + reason
    stats.json                           aggregate counts

Run from WSL, e.g.

    LP_NUM_THREADS=3 python episode_gen.py \
        --out /home/sky/ece498/data --scenes train --num 6 --seed 0

Frames are only kept when the agent actually walked there: a MoveAhead that
collides is repaired with Teleport, and the repair count is recorded so the
report can state how often it happened.
"""

import argparse
import json
import math
import os
import random
import sys
import time

from PIL import Image

import constants as C
import instructions as I
import nav_graph as G
from simenv import (SimEnv, RenderFailure, is_success, goal_visible,
                    planar_dist, pose_of)


def log(msg):
    sys.stderr.write(msg + "\n")
    sys.stderr.flush()


def safe_restart(env, scene, label=""):
    """Restart Unity with one retry. False means the simulator is gone for good."""
    for attempt in range(2):
        try:
            env.restart(scene)
            return True
        except Exception as exc:
            log("restart failed (%d/2) %s: %s" % (attempt + 1, label, exc))
            time.sleep(3)
    return False


def dump_failed_frame(frame, out_dir, scene):
    """Keep the frame that tripped the render check so the cause can be seen."""
    if frame is None:
        return None
    d = os.path.join(out_dir, "_render_failures")
    try:
        os.makedirs(d, exist_ok=True)
        name = "%s_%s.jpg" % (scene, time.strftime("%H%M%S"))
        path = os.path.join(d, name)
        Image.fromarray(frame).save(path, quality=85)
        return path
    except Exception:
        return None


def pick_start(env, rng, nodes):
    """Random reachable node + random cardinal yaw. Returns the event."""
    key = rng.choice(sorted(nodes))
    node = nodes[key]
    yaw = rng.choice([0, 90, 180, 270])
    pose = {"x": node["x"], "y": node["y"], "z": node["z"],
            "yaw": yaw, "horizon": C.HORIZON}
    return env.teleport(pose), pose


def replay(env, path, start_pose, goal, rng):
    """Walk the node path, then turn to face the goal.

    Returns (actions, frames, teleports, aligned) or None.

    The final alignment matters: arriving at the nearest reachable node with the
    heading the agent happened to walk in with left the goal out of frame 64% of
    the time, which makes the trailing Done label unlearnable. Standing still and
    turning until the goal is in view fixes that without changing the path.
    """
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

    for a, b in zip(path, path[1:]):
        target = G.yaw_between(a, b)
        for r in G.turn_actions(yaw, target, rng):
            do(r)

        ev = env.step(C.MOVE)
        if not ev.metadata["lastActionSuccess"]:
            # Narrow doorway / agent radius: snap to the node the expert intended.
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
        if goal_visible(env.controller.last_event, goal["objectId"]):
            aligned = True
            break

    return actions, frames, teleports, aligned


def save_episode(env, out_dir, episode_id, scene, split, instruction, template_id,
                 goal, start_pose, actions, frames, teleports):
    fdir = os.path.join(out_dir, "frames", episode_id)
    os.makedirs(fdir, exist_ok=True)
    rel = []
    for k, (frame, pose) in enumerate(frames):
        name = "%03d.jpg" % k
        Image.fromarray(frame).save(
            os.path.join(fdir, name), quality=C.JPEG_QUALITY, optimize=True)
        rel.append({"step": k, "file": "frames/%s/%s" % (episode_id, name), "pose": pose})

    last_ev = env.controller.last_event
    record = {
        "episode_id": episode_id,
        "scene": scene,
        "room_type": C.room_type(scene),
        "split": split,
        "goal_object_id": goal["objectId"],
        "goal_object_type": goal["objectType"],
        "goal_position": goal["position"],
        "instruction": instruction,
        "template_id": template_id,
        "start_pose": start_pose,
        "frames": rel,
        # labels[i] is the expert action taken from observation frames[i];
        # the last entry is always Done.
        "labels": actions + [C.DONE],
        "num_frames": len(rel),
        "num_move_actions": sum(1 for a in actions if a == C.MOVE),
        "teleports_used": teleports,
        "success": is_success(last_ev, goal["objectId"]),
        "goal_visible_at_end": goal_visible(last_ev, goal["objectId"]),
        "goal_dist_at_end": round(planar_dist(
            last_ev.metadata["agent"]["position"],
            goal["position"]), 3),
    }
    os.makedirs(os.path.join(out_dir, "episodes", split), exist_ok=True)
    path = os.path.join(out_dir, "episodes", split, episode_id + ".json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2)
    return record, path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/home/sky/ece498/data")
    ap.add_argument("--scenes", default="train",
                    help="comma list of floor plans, or one of: train/val/test/heldout/all")
    ap.add_argument("--num", type=int, default=4, help="total episodes to keep")
    ap.add_argument("--limit-per-scene", type=int, default=0, help="0 = derive from --num")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--backend", default="cpu", choices=["cpu", "gpu"],
                    help="cpu = llvmpipe (stable, ~4.9 fps). gpu = Mesa d3d12 "
                         "(5-8x faster but loses the device after ~30 scenes)")
    ap.add_argument("--restart-every", type=int, default=0,
                    help="restart the Unity process every N scenes (0 = never)")
    ap.add_argument("--restart-every-episodes", type=int, default=80,
                    help="restart every N finished episodes. The GPU leak is per "
                         "rendered frame, not per scene: the old run degraded after "
                         "~250 episodes inside one Unity process (0 = never)")
    ap.add_argument("--resume", action="store_true",
                    help="skip episodes already listed in episodes.jsonl")
    ap.add_argument("--min-moves", type=int, default=C.MIN_MOVE_ACTIONS)
    ap.add_argument("--max-moves", type=int, default=C.MAX_MOVE_ACTIONS)
    ap.add_argument("--max-teleports", type=int, default=3)
    ap.add_argument("--allow-invisible", action="store_true",
                    help="keep episodes where the goal is not in view at the end")
    ap.add_argument("--max-attempts", type=int, default=12, help="start poses to try per episode")
    ap.add_argument("--max-render-failures", type=int, default=6,
                    help="give up on a scene after this many render failures")
    ap.add_argument("--dump-failures", action=argparse.BooleanOptionalAction,
                    default=True,
                    help="save the frames that tripped the render check")
    args = ap.parse_args()

    if args.scenes in ("train", "val", "test", "heldout"):
        scenes = C.all_scenes([args.scenes])
    elif args.scenes == "all":
        scenes = C.all_scenes()
    else:
        scenes = [s.strip() for s in args.scenes.split(",") if s.strip()]

    per_scene = args.limit_per_scene or max(1, args.num // len(scenes))
    random.Random("scene-order:%d" % args.seed).shuffle(scenes)

    os.makedirs(args.out, exist_ok=True)
    idx_path = os.path.join(args.out, "episodes.jsonl")
    rej_path = os.path.join(args.out, "rejected.jsonl")
    stats_path = os.path.join(args.out, "stats.json")

    # episodes.jsonl is the source of truth for --resume: an interrupted run can
    # be continued without regenerating (or duplicating) finished episodes.
    done_ids = set()
    resumed_episodes = 0
    resumed_samples = 0
    if args.resume and os.path.exists(idx_path):
        with open(idx_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                done_ids.add(row["episode_id"])
                resumed_episodes += 1
                resumed_samples += row.get("num_samples", 0)
        log("resume: %d episodes already on disk" % len(done_ids))

    kept = len(done_ids)
    rejected = 0
    stats = {"episodes": resumed_episodes, "samples": resumed_samples,
             "by_split": {}, "by_room_type": {},
             "moves": {}, "goal_types": {}, "teleports": 0, "reject_reasons": {},
             "render_failures": 0, "unity_crashes": 0, "restarts": 0,
             "bad_tile_frac": []}
    stats["episodes_this_run"] = 0
    stats["samples_this_run"] = 0
    t_start = time.time()

    def dump_stats():
        """Write stats after every episode: Ctrl+C must never cost us the counts."""
        stats["seconds"] = round(time.time() - t_start, 1)
        stats["kept_total"] = kept
        stats["rejected"] = rejected
        stats["bad_tile_frac_n"] = len(stats["bad_tile_frac"])
        tmp = stats_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(stats, f, indent=2)
        os.replace(tmp, stats_path)

    dump_stats()
    env = SimEnv(scenes[0], backend=args.backend)
    scenes_since_restart = 0
    eps_since_restart = 0
    try:
        for scene in scenes:
            if kept >= args.num:
                break
            split = C.split_of(scene)

            if args.restart_every and scenes_since_restart >= args.restart_every:
                env.restart(scene)
                stats["restarts"] += 1
                scenes_since_restart = 0
                log("-- restarted Unity process --")

            for _reload in range(3):
                try:
                    env.reset(scene)
                    nodes, adj = env.graph(scene)
                    break
                except Exception as exc:
                    log("scene load failed (%s); restarting" % exc)
                    env.restart(scene)
                    stats["restarts"] += 1
            else:
                log("[%s] giving up after 3 load failures" % scene)
                continue
            scenes_since_restart += 1
            log("[%s] nodes=%d split=%s" % (scene, len(nodes), split))

            prefix = scene.lower().replace("floorplan", "fp")
            seq = 0
            scene_failures = 0
            for _ in range(per_scene):
                if kept >= args.num:
                    break
                if scene_failures >= args.max_render_failures:
                    log("[%s] %d render failures in this scene, skipping it"
                        % (scene, scene_failures))
                    break
                episode_id = "%s_%05d" % (prefix, seq)
                seq += 1
                if episode_id in done_ids:
                    continue
                done = False
                for attempt in range(args.max_attempts):
                    # Seeded by string: hash() is randomised per process, which
                    # would make the dataset non-reproducible across runs.
                    rng = random.Random("ep:%d:%s:%d:%d" % (args.seed, scene, seq, attempt))
                    try:
                        ev, start_pose = pick_start(env, rng, nodes)
                    except Exception as exc:
                        # Unity can die between episodes. This is the one sim call
                        # outside replay(), and an uncaught death here used to take
                        # down the whole batch.
                        if "Unity process has exited" not in str(exc):
                            raise
                        log("UNITY EXITED in pick_start: %s" % exc)
                        stats["unity_crashes"] += 1
                        scene_failures += 1
                        if not safe_restart(env, scene, "pick_start"):
                            raise
                        stats["restarts"] += 1
                        continue
                    if not ev.metadata["lastActionSuccess"]:
                        continue

                    goals = I.candidate_goals(ev.metadata["objects"], start_pose)
                    rng.shuffle(goals)
                    start_key = G.nearest_node(nodes, start_pose["x"], start_pose["z"])

                    for goal in goals:
                        gkey = G.goal_node(nodes, goal["position"])
                        path = G.bfs(nodes, adj, start_key, gkey)
                        if path is None:
                            reason = "unreachable_goal"
                        elif not (args.min_moves <= len(path) - 1 <= args.max_moves):
                            reason = "path_length"
                        else:
                            reason = None

                        if reason:
                            # Candidate-level rejection: counted only. Writing one
                            # line per candidate would produce a multi-GB log.
                            rejected += 1
                            stats["reject_reasons"][reason] = stats["reject_reasons"].get(reason, 0) + 1
                            continue

                        try:
                            out = replay(env, path, start_pose, goal, rng)
                        except RenderFailure as exc:
                            # Nothing from this attempt is written; the frames
                            # list is discarded. Keep the bad frame for inspection
                            # so the filter can be calibrated on real evidence.
                            log("RENDER FAILURE: %s" % exc)
                            stats["render_failures"] += 1
                            scene_failures += 1
                            if args.dump_failures:
                                dump_failed_frame(exc.frame, args.out, scene)
                            if not safe_restart(env, scene, "render"):
                                log("cannot recover the simulator, aborting")
                                raise
                            stats["restarts"] += 1
                            continue
                        except Exception as exc:
                            if "Unity process has exited" not in str(exc):
                                raise
                            log("UNITY EXITED: %s" % exc)
                            stats["unity_crashes"] += 1
                            scene_failures += 1
                            if not safe_restart(env, scene, "unity"):
                                log("cannot recover the simulator, aborting")
                                raise
                            stats["restarts"] += 1
                            continue
                        if out is None:
                            reason = "replay_failed"
                            rejected += 1
                            stats["reject_reasons"][reason] = stats["reject_reasons"].get(reason, 0) + 1
                            with open(rej_path, "a", encoding="utf-8") as f:
                                f.write(json.dumps({"scene": scene, "goal": goal["objectId"],
                                                    "reason": reason}) + "\n")
                            continue
                        actions, frames, teleports, aligned = out

                        # The expert must move exactly once per path edge. Comparing
                        # whole action lists no longer works now that 180 degree
                        # turns are randomised and the tail is a free alignment.
                        if actions.count(C.MOVE) != len(path) - 1:
                            raise RuntimeError(
                                "expert moved %d times along a %d-edge path in %s"
                                % (actions.count(C.MOVE), len(path) - 1, scene))
                        if teleports > args.max_teleports:
                            rejected += 1
                            stats["reject_reasons"]["too_many_teleports"] = \
                                stats["reject_reasons"].get("too_many_teleports", 0) + 1
                            continue

                        last_ev = env.controller.last_event
                        if not is_success(last_ev, goal["objectId"]):
                            rejected += 1
                            stats["reject_reasons"]["goal_too_far"] = \
                                stats["reject_reasons"].get("goal_too_far", 0) + 1
                            continue
                        if not args.allow_invisible and not aligned:
                            rejected += 1
                            stats["reject_reasons"]["goal_not_visible"] = \
                                stats["reject_reasons"].get("goal_not_visible", 0) + 1
                            continue

                        tid = rng.choice(I.eligible_template_ids(split))
                        instruction = I.make_instruction(goal["objectType"], tid)

                        record, path_on_disk = save_episode(
                            env, args.out, episode_id, scene, split, instruction, tid,
                            goal, start_pose, actions, frames, teleports)

                        with open(idx_path, "a", encoding="utf-8") as f:
                            f.write(json.dumps({
                                "episode_id": episode_id,
                                "scene": scene,
                                "split": split,
                                "instruction": instruction,
                                "goal_object_type": goal["objectType"],
                                "num_samples": len(record["labels"]),
                                "num_move_actions": record["num_move_actions"],
                                "teleports_used": teleports,
                                "goal_visible_at_end": record["goal_visible_at_end"],
                                "json": os.path.relpath(path_on_disk, args.out),
                            }) + "\n")

                        kept += 1
                        stats["episodes"] += 1
                        stats["episodes_this_run"] += 1
                        stats["samples"] += len(record["labels"])
                        stats["samples_this_run"] += len(record["labels"])
                        stats["teleports"] += teleports
                        for key, bucket in (("split", "by_split"), ("room_type", "by_room_type")):
                            v = record[key]
                            stats[bucket][v] = stats[bucket].get(v, 0) + 1
                        stats["goal_types"][goal["objectType"]] = \
                            stats["goal_types"].get(goal["objectType"], 0) + 1
                        for a in actions:
                            stats["moves"][a] = stats["moves"].get(a, 0) + 1

                        log("[%s] ok %s goal=%s moves=%d samples=%d tp=%d  (%.0fs)"
                            % (scene, episode_id, goal["objectType"],
                               record["num_move_actions"], len(record["labels"]),
                               teleports, time.time() - t_start))
                        stats["bad_tile_frac"].append(round(env.last_bad_frac, 3))
                        dump_stats()
                        scene_failures = 0
                        done = True

                        eps_since_restart += 1
                        if (args.restart_every_episodes
                                and eps_since_restart >= args.restart_every_episodes):
                            env.restart(scene)
                            stats["restarts"] += 1
                            eps_since_restart = 0
                            scenes_since_restart = 0
                            log("-- restarted Unity process after %d episodes --"
                                % args.restart_every_episodes)
                        break
                    if done:
                        break
    finally:
        try:
            dump_stats()
            env.stop()
        except Exception:
            pass

    log("\nkept=%d rejected=%d samples=%d in %.0fs"
        % (kept, rejected, stats["samples"], stats["seconds"]))
    if stats["moves"]:
        total = sum(stats["moves"].values())
        log("action distribution: " + ", ".join(
            "%s=%.1f%%" % (k, 100.0 * v / total) for k, v in sorted(stats["moves"].items())))
    log("reject reasons: %s" % json.dumps(stats["reject_reasons"]))


if __name__ == "__main__":
    main()
