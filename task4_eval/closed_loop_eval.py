"""Task 4 - closed-loop evaluation of navigation policies in AI2-THOR.

The agent starts at each episode's recorded start pose and acts on its own:
    current view + instruction + recent actions -> policy -> action -> simulator -> new view ...
until it says Done or hits --max-steps. One JSON line per episode is appended to
<out>/episodes.jsonl (so an interrupted run can be resumed), and <out>/summary.json
holds the aggregate metrics.

Policies
    expert   replay the expert's recorded actions (sanity check: should succeed ~100%)
    random   uniform random action each step (seeded)
    forward  always MoveAhead (never stops; shows how far "just walk" gets)
    model    Qwen3-VL-2B, optionally with Austin's LoRA adapter (--adapter)

Examples (run from the repo root, inside WSL):
    python task4_eval/closed_loop_eval.py --policy expert --limit 5 --out runs/expert_check
    python task4_eval/closed_loop_eval.py --policy model --out runs/base_model
    python task4_eval/closed_loop_eval.py --policy model --adapter adapters/final --out runs/finetuned
    python task4_eval/closed_loop_eval.py --summarize runs/finetuned
"""

import argparse
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "task2_vln"))
from navigation_prompt import ACTIONS, user_prompt  # noqa: E402  same prompt as training

MOVES = ("MoveAhead", "RotateLeft", "RotateRight")
THRESHOLDS = (1.5, 2.0)  # metres; 1.5 is the dataset's success rule (navgen C.SUCCESS_DIST), 2.0 is the soft check (data README 6.3)


# ---------------------------------------------------------------------------
# Simulator
# ---------------------------------------------------------------------------
# Siyuan's navgen/ is the source of truth: same Controller settings, same teleport,
# same success check (planar distance to the goal object's live position) and the
# same corrupted-frame detector as data generation.
sys.path.insert(0, str(REPO / "navgen"))
import constants as C  # noqa: E402
from simenv import SimEnv, find_object, is_success, planar_dist  # noqa: E402

assert tuple(C.ACTIONS) == tuple(ACTIONS), "navgen and task2 action lists disagree"


class Sim:
    """Evaluation view of navgen.SimEnv: reset to a pose, step, report pose and goal distance."""

    def __init__(self, first_scene):
        # Data was rendered with llvmpipe (data README 5.9); force it so a laptop's
        # integrated GPU driver cannot produce half-corrupted frames.
        os.environ["LIBGL_ALWAYS_SOFTWARE"] = "1"
        self.env = SimEnv(first_scene, backend="cpu")
        self.event = None
        self.goal_id = None

    def reset(self, scene, pose, goal_id):
        self.env.reset(scene)
        self.event = self.env.teleport(pose)
        if not self.event.metadata["lastActionSuccess"]:
            raise RuntimeError(f"Teleport to start pose failed in {scene}: "
                               f"{self.event.metadata.get('errorMessage')}")
        if find_object(self.event, goal_id) is None:
            raise RuntimeError(f"Goal object {goal_id} not found in {scene}")
        self.goal_id = goal_id
        return self.frame(), self.pose()

    def step(self, action):
        self.event = self.env.step(action)
        return self.frame(), self.pose(), bool(self.event.metadata["lastActionSuccess"])

    def frame(self):
        from PIL import Image
        rgb, _ = self.env.capture(self.event)  # raises RenderFailure on static/black frames
        return Image.fromarray(rgb)

    def pose(self):
        a = self.event.metadata["agent"]
        return {"x": a["position"]["x"], "y": a["position"]["y"], "z": a["position"]["z"],
                "yaw": round(a["rotation"]["y"]) % 360, "horizon": a["cameraHorizon"]}

    def goal_dist(self):
        return planar_dist(self.event.metadata["agent"]["position"],
                           find_object(self.event, self.goal_id)["position"])

    def success(self, threshold):
        return is_success(self.event, self.goal_id, max_dist=threshold)

    def close(self):
        self.env.stop()


# ---------------------------------------------------------------------------
# Policies
# ---------------------------------------------------------------------------
class ExpertPolicy:
    name = "expert"

    def reset(self, ep):
        self.labels, self.i = list(ep["labels"]), 0

    def act(self, image, instruction, past):
        a = self.labels[self.i] if self.i < len(self.labels) else "Done"
        self.i += 1
        return a, a


class RandomPolicy:
    name = "random"

    def __init__(self, seed):
        self.rng = random.Random(seed)

    def reset(self, ep):
        pass

    def act(self, image, instruction, past):
        a = self.rng.choice(ACTIONS)
        return a, a


class ForwardPolicy:
    name = "forward"

    def reset(self, ep):
        pass

    def act(self, image, instruction, past):
        return "MoveAhead", "MoveAhead"


def parse_action(text):
    """Return (action, valid). Exact match first, then the first action word in the reply."""
    t = text.strip()
    if t in ACTIONS:
        return t, True
    hits = [(m.start(), a) for a in ACTIONS for m in re.finditer(a, t, flags=re.IGNORECASE)]
    if hits:
        return min(hits)[1], False  # recognisable but not clean -> counted as invalid format
    return None, False


class ModelPolicy:
    """Qwen3-VL-2B (+ optional LoRA) on CPU, prompted exactly like LLaMA-Factory training.

    LLaMA-Factory's qwen3_vl_nothink template produced, for every sample:
        <|im_start|>user\n<|vision_start|>[image]<|vision_end|>\nGoal: ...<|im_end|>\n<|im_start|>assistant\n
    (no system message) - checked against task3_train/saves/final/predict_heldout/generated_predictions.jsonl.
    """

    name = "model"

    def __init__(self, base, adapter=None, history=4, dtype="float32", threads=None, invalid_fallback="MoveAhead"):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        if threads:
            torch.set_num_threads(threads)
        torch_dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16}[dtype]
        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(base)
        model = AutoModelForImageTextToText.from_pretrained(base, torch_dtype=torch_dtype)
        if adapter:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
            self.name = "model+lora"
        self.model = model.eval()
        self.history = history
        self.fallback = invalid_fallback

    def reset(self, ep):
        pass

    def build_text(self, instruction, past):
        body = user_prompt(instruction, past, self.history)
        assert body.startswith("<image>")
        body = body.replace("<image>", "<|vision_start|><|image_pad|><|vision_end|>", 1)
        return f"<|im_start|>user\n{body}<|im_end|>\n<|im_start|>assistant\n"

    def act(self, image, instruction, past):
        inputs = self.processor(text=[self.build_text(instruction, past)], images=[image], return_tensors="pt")
        with self.torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=8, do_sample=False)
        reply = self.processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
        action, valid = parse_action(reply)
        if action is None:
            action = self.fallback
        return action, reply if not valid else action


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def repeat_metrics(actions):
    """Signs of dithering / looping in the agent's own action sequence."""
    moves = [a for a in actions if a != "Done"]
    flips = sum(1 for a, b in zip(moves, moves[1:]) if {a, b} == {"RotateLeft", "RotateRight"})
    longest_rot, run, prev = 0, 0, None
    for a in moves:
        run = run + 1 if (a == prev and a.startswith("Rotate")) else (1 if a.startswith("Rotate") else 0)
        longest_rot, prev = max(longest_rot, run), a
    return {"left_right_flips": flips,
            "longest_same_rotation": longest_rot,
            "full_spins": longest_rot // 4}


def frame_diff(a, b):
    """Mean absolute pixel difference (0-255) between two PIL images of the same size."""
    from PIL import ImageChops, ImageStat
    if a.size != b.size:
        b = b.resize(a.size)
    return round(sum(ImageStat.Stat(ImageChops.difference(a.convert("RGB"), b.convert("RGB"))).mean) / 3, 2)


# ---------------------------------------------------------------------------
# Episode loop
# ---------------------------------------------------------------------------
def run_episode(sim, policy, ep, max_steps, history, data_dir, video_dir=None):
    image, pose = sim.reset(ep["scene"], ep["start_pose"], ep["goal_object_id"])

    # Sanity: our start view should look like the dataset's first frame (same scene setup / camera).
    start_diff = None
    first = data_dir / ep["frames"][0]["file"]
    if first.exists():
        from PIL import Image
        start_diff = frame_diff(image, Image.open(first))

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
        if action == "Done":
            stopped = True
            frames[-1] = (frames[-1][0], action)
            break
        t0 = time.perf_counter()
        image, pose, ok = sim.step(action)
        t_sim += time.perf_counter() - t0
        blocked += (action == "MoveAhead" and not ok)
        min_dist = min(min_dist, sim.goal_dist())
        frames[-1] = (frames[-1][0], action)
        frames.append((image, None))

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


def write_video(frames, ep, result, video_dir, fps=2):
    from PIL import ImageDraw
    tmp = video_dir / f"{ep['episode_id']}_frames"
    tmp.mkdir(parents=True, exist_ok=True)
    verdict = "SUCCESS" if result["success_1_5"] else "FAIL"
    for i, (img, act) in enumerate(frames):
        canvas = img.convert("RGB").copy()
        d = ImageDraw.Draw(canvas)
        d.rectangle([0, 0, canvas.width, 38], fill=(0, 0, 0))
        d.text((6, 4), f"{ep['instruction']}", fill=(255, 255, 255))
        d.text((6, 20), f"step {i}  action: {act or '-'}", fill=(255, 220, 80))
        if i == len(frames) - 1:
            d.text((6, canvas.height - 18), f"{verdict}  dist {result['final_dist']:.2f} m",
                   fill=(80, 255, 80) if verdict == "SUCCESS" else (255, 90, 90))
        canvas.save(tmp / f"{i:03d}.jpg", quality=90)
    mp4 = video_dir / f"{ep['episode_id']}_{verdict.lower()}.mp4"
    if shutil.which("ffmpeg"):
        r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps),
                            "-i", str(tmp / "%03d.jpg"), "-c:v", "libx264", "-preset", "veryfast",
                            "-pix_fmt", "yuv420p", str(mp4)])
        if r.returncode == 0:
            shutil.rmtree(tmp)
    # without ffmpeg the annotated JPEGs stay in <episode>_frames/


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
def summarize(out):
    rows = [json.loads(l) for l in (out / "episodes.jsonl").open(encoding="utf-8")]
    n = len(rows)
    if not n:
        print("No episodes yet.")
        return {}
    mean = lambda k: round(sum(r[k] for r in rows) / n, 4)  # noqa: E731
    dists = sorted(r["final_dist"] for r in rows)
    s = {
        "policy": rows[0]["policy"], "episodes": n,
        "success_1.5m": mean("success_1_5"), "success_2.0m": mean("success_2_0"),
        "oracle_success_1.5m": mean("oracle_success_1_5"),
        "spl_1.5m": mean("spl_1_5"),
        "stopped_by_itself": mean("stopped"), "timeouts": mean("timeout"),
        "final_dist_median": dists[n // 2], "final_dist_mean": round(sum(dists) / n, 3),
        "steps_mean": mean("steps"), "expert_steps_mean": mean("expert_steps"),
        "left_right_flips_per_ep": mean("left_right_flips"),
        "episodes_with_full_spin": round(sum(r["full_spins"] > 0 for r in rows) / n, 4),
        "revisited_states_per_ep": mean("revisited_states"),
        "blocked_moves_per_ep": mean("blocked_moves"),
        "invalid_outputs_total": sum(r["invalid_outputs"] for r in rows),
        "policy_s_per_step": mean("policy_s_per_step"), "sim_s_per_step": mean("sim_s_per_step"),
        "action_counts": dict(Counter(a for r in rows for a in r["actions"])),
        "success_1.5m_by_room": {},
        "success_1.5m_by_template": {},
    }
    for key, field in (("success_1.5m_by_room", "room_type"), ("success_1.5m_by_template", "template_id")):
        groups = {}
        for r in rows:
            groups.setdefault(str(r[field]), []).append(r["success_1_5"])
        s[key] = {g: f"{sum(v)}/{len(v)}" for g, v in sorted(groups.items())}
    diffs = [r["start_frame_diff"] for r in rows if r["start_frame_diff"] is not None]
    if diffs:
        s["start_frame_diff_max"] = max(diffs)
    (out / "summary.json").write_text(json.dumps(s, indent=2), encoding="utf-8")
    # flat CSV for Task 5 (one row per episode, action list as a string)
    import csv
    with (out / "episodes.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow({**r, "actions": " ".join(r["actions"])})
    print(json.dumps({k: v for k, v in s.items() if not isinstance(v, dict)}, indent=2))
    return s


# ---------------------------------------------------------------------------
def load_episodes(data_dir, split, only=None, limit=None):
    files = sorted((data_dir / "episodes" / split).glob("*.json"))
    eps = [json.loads(f.read_text(encoding="utf-8")) for f in files]
    if only:
        keep = set(only)
        eps = [e for e in eps if e["episode_id"] in keep]
    return eps[:limit] if limit else eps


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--policy", choices=("expert", "random", "forward", "model"))
    p.add_argument("--out", type=Path, help="output folder for this run")
    p.add_argument("--summarize", type=Path, metavar="RUN_DIR", help="only (re)build summary for a finished run")
    p.add_argument("--data", type=Path, default=REPO / "data", help="Siyuan's data folder (episodes/ + frames/)")
    p.add_argument("--split", default="heldout", choices=("train", "val", "test", "heldout"))
    p.add_argument("--episodes", nargs="*", help="only these episode ids")
    p.add_argument("--limit", type=int, help="first N episodes (for quick tests)")
    p.add_argument("--max-steps", type=int, default=50, help="longest expert episode is 39 steps")
    p.add_argument("--history", type=int, default=4, help="must match the training data (vln_h4 -> 4)")
    p.add_argument("--base-model", default="Qwen/Qwen3-VL-2B-Instruct")
    p.add_argument("--adapter", help="folder with adapter_config.json + adapter_model.safetensors")
    p.add_argument("--dtype", default="float32", choices=("float32", "bfloat16"),
                   help="float32 is usually faster on laptop CPUs; bfloat16 halves RAM (~5 GB vs ~9 GB)")
    p.add_argument("--threads", type=int, help="CPU threads for PyTorch (default: all)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-video", action="store_true")
    a = p.parse_args()

    if a.summarize:
        summarize(a.summarize)
        return
    if not (a.policy and a.out):
        p.error("--policy and --out are required (or use --summarize RUN_DIR)")

    a.out.mkdir(parents=True, exist_ok=True)
    log = a.out / "episodes.jsonl"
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
        policy = ModelPolicy(a.base_model, a.adapter, a.history, a.dtype, a.threads)
    else:
        policy = policy()

    video_dir = None if a.no_video else a.out / "videos"
    if video_dir:
        video_dir.mkdir(exist_ok=True)
    sim = Sim(eps[0]["scene"])
    try:
        for i, ep in enumerate(eps, 1):
            t0 = time.time()
            r = run_episode(sim, policy, ep, a.max_steps, a.history, a.data, video_dir)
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
