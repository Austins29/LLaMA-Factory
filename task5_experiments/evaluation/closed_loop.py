"""Task 5 closed-loop runs with per-step traces and the candidate scene split."""
import argparse
import json
from pathlib import Path
import sys
import time

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from task4_eval.closed_loop_eval import (
    ACTIONS, THRESHOLDS, ExpertPolicy, ForwardPolicy, ModelPolicy as BaseModelPolicy,
    RandomPolicy, Sim, frame_diff, load_episodes, repeat_metrics, summarize, write_video,
)


class ModelPolicy(BaseModelPolicy):
    def __init__(self, *args, image_side=320, **kwargs):
        super().__init__(*args, **kwargs)
        self.image_side = image_side

    def act(self, image, instruction, past):
        if self.image_side:
            from PIL import Image
            image = image.resize((self.image_side, self.image_side), Image.Resampling.BICUBIC)
        return super().act(image, instruction, past)


# Keep Task 4 scoring and timing boundaries. Trace I/O is outside policy inference.
def run_episode(sim, policy, ep, max_steps, history, data_dir, video_dir=None, trace_dir=None, save_frames=True):
    image, pose = sim.reset(ep["scene"], ep["start_pose"], ep["goal_object_id"])

    # Sanity: our start view should look like the dataset's first frame (same scene setup / camera).
    start_diff = None
    first = data_dir / ep["frames"][0]["file"]
    if first.exists():
        from PIL import Image
        start_diff = frame_diff(image, Image.open(first))

    trace = None
    if trace_dir is not None:
        if __package__:
            from .trace_steps import Trace
        else:
            from trace_steps import Trace
        trace = Trace(trace_dir, ep, image, save_frames)
    policy.reset(ep)
    actions, raw_invalid, blocked, visited, revisits = [], 0, 0, set(), 0
    min_dist = sim.goal_dist()
    t_policy = t_sim = 0.0
    frames = [(image, None)]
    stopped = False
    for _ in range(max_steps):
        key = (round(pose["x"], 2), round(pose["z"], 2), pose["yaw"])
        revisits += key in visited
        visited.add(key)

        t0 = time.perf_counter()
        action, raw = policy.act(image, ep["instruction"], actions)
        t_policy += time.perf_counter() - t0
        raw_invalid += raw != action
        actions.append(action)
        if trace:
            before, old_image = trace.state(sim, pose), image
        if action == "Done":
            if trace:
                trace.add(before, sim, pose, image, image, action, raw, None)
            stopped = True
            frames[-1] = (frames[-1][0], action)
            break
        t0 = time.perf_counter()
        image, pose, ok = sim.step(action)
        t_sim += time.perf_counter() - t0
        if trace:
            trace.add(before, sim, pose, old_image, image, action, raw, ok)
        blocked += (action == "MoveAhead" and not ok)
        min_dist = min(min_dist, sim.goal_dist())
        frames[-1] = (frames[-1][0], action)
        frames.append((image, None))

    if trace:
        trace.finish()
    dist = sim.goal_dist()
    agent_moves = actions.count("MoveAhead")
    expert_moves = ep["num_move_actions"]
    result = {
        "episode_id": ep["episode_id"], "scene": ep["scene"], "split": ep["split"],
        "room_type": ep["room_type"], "goal": ep["goal_object_type"],
        "instruction": ep["instruction"], "template_id": ep["template_id"],
        "policy": policy.name,
        "stopped": stopped, "timeout": not stopped,
        "final_dist": round(dist, 3), "min_dist": round(min_dist, 3),
        "steps": len(actions), "expert_steps": len(ep["labels"]),
        "agent_moves": agent_moves, "expert_moves": expert_moves,
        "blocked_moves": blocked, "revisited_states": revisits,
        "invalid_outputs": raw_invalid,
        "policy_s_per_step": round(t_policy / max(1, len(actions)), 3),
        "sim_s_per_step": round(t_sim / max(1, len(actions)), 3),
        "start_frame_diff": start_diff,
        "actions": actions,
        **repeat_metrics(actions),
    }
    for th in THRESHOLDS:
        tag = str(th).replace(".", "_")
        ok = stopped and sim.success(th)  # must stop by itself near the goal
        result[f"success_{tag}"] = ok
        result[f"oracle_success_{tag}"] = min_dist <= th  # got close at some point
        result[f"spl_{tag}"] = round(ok * expert_moves / max(agent_moves, expert_moves, 1), 4)
    if video_dir is not None:
        write_video(frames, ep, result, video_dir)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--policy", choices=("expert", "random", "forward", "model"))
    p.add_argument("--out", type=Path, help="output folder for this run")
    p.add_argument("--summarize", type=Path, metavar="RUN_DIR", help="only (re)build summary for a finished run")
    p.add_argument("--data", type=Path, default=REPO / "data", help="Task 1 data folder (episodes/ + frames/)")
    p.add_argument("--split", default="val", choices=("train", "val", "test", "heldout"))
    p.add_argument("--episodes", nargs="*", help="only these episode ids")
    p.add_argument("--limit", type=int, help="first N episodes (for quick tests)")
    p.add_argument("--max-steps", type=int, default=50, help="longest expert episode is 39 steps")
    p.add_argument("--history", type=int, default=4, help="must match the training data (vln_h4 -> 4)")
    p.add_argument("--base-model", default="Qwen/Qwen3-VL-2B-Instruct")
    p.add_argument("--image-side", type=int, choices=(320, 448), default=320,
                   help="Bicubic RGB size before the model processor.")
    p.add_argument("--adapter", help="folder with adapter_config.json + adapter_model.safetensors")
    p.add_argument("--dtype", default="float32", choices=("float32", "bfloat16"),
                   help="float32 is usually faster on laptop CPUs; bfloat16 halves RAM (~5 GB vs ~9 GB)")
    p.add_argument("--threads", type=int, help="CPU threads for PyTorch (default: all)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--trace", action="store_true", help="save step logs and PNG frames under OUT/traces")
    p.add_argument("--no-video", action="store_true")
    a = p.parse_args()

    if a.summarize:
        summarize(a.summarize)
        return
    if not (a.policy and a.out):
        p.error("--policy and --out are required (or use --summarize RUN_DIR)")

    with (REPO / "task5_experiments/dataset_analysis/candidate.jsonl").open() as f:
        allowed = [row["episode_id"] for row in map(json.loads, f) if row["split"] == a.split]
    if a.episodes is not None and (not a.episodes or not set(a.episodes) <= set(allowed)):
        p.error("Episode IDs must belong to the selected Task 5 split")
    a.episodes = a.episodes or allowed
    a.out.mkdir(parents=True, exist_ok=True)
    log = a.out / "episodes.jsonl"
    config_path = a.out / "config.json"
    if log.exists() and config_path.exists():
        previous = json.loads(config_path.read_text(encoding="utf-8"))
        if any(previous.get(k) != str(v) for k,v in vars(a).items()):
            p.error("Run configuration changed. Choose a new output folder.")
    done = {json.loads(l)["episode_id"] for l in log.open(encoding="utf-8")} if log.exists() else set()
    eps = [e for e in load_episodes(a.data, a.split, a.episodes, a.limit) if e["episode_id"] not in done]
    print(f"{len(done)} episodes already done, {len(eps)} to run.")
    if not eps:
        summarize(a.out)
        return
    (a.out / "config.json").write_text(json.dumps({k: str(v) for k, v in vars(a).items()}, indent=2))

    policy = {"expert": ExpertPolicy, "forward": ForwardPolicy}.get(a.policy)
    if a.policy == "random":
        policy = RandomPolicy(a.seed)
    elif a.policy == "model":
        print("Loading model (first time downloads ~4.5 GB)...")
        policy = ModelPolicy(a.base_model, a.adapter, a.history, a.dtype, a.threads, image_side=a.image_side)
    else:
        policy = policy()

    video_dir = None if a.no_video else a.out / "videos"
    if video_dir:
        video_dir.mkdir(exist_ok=True)
    sim = Sim(eps[0]["scene"])
    try:
        for i, ep in enumerate(eps, 1):
            t0 = time.time()
            r = run_episode(sim, policy, ep, a.max_steps, a.history, a.data, video_dir,
                            a.out/"traces" if a.trace else None)
            with log.open("a", encoding="utf-8") as f:
                f.write(json.dumps(r) + "\n")
            print(f"[{i}/{len(eps)}] {r['episode_id']:<12} {r['goal']:<14} "
                  f"{'OK  ' if r['success_1_5'] else 'FAIL'} dist {r['final_dist']:.2f} m  "
                  f"steps {r['steps']:>2}/{r['expert_steps']:<2} start_diff {r['start_frame_diff']}  "
                  f"{time.time() - t0:.0f}s")
    finally:
        sim.close()
    summarize(a.out)


if __name__ == "__main__":
    main()
