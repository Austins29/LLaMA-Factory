"""Task 4 - compare finished closed-loop runs and write runs/comparison.md.

Reads runs/<name>/episodes.jsonl for every run given (default: expert random forward base_model finetuned),
and produces:
  1. the main results table (one row per policy)
  2. failure categories for each model run (why did it fail?)
  3. a paired comparison untuned vs fine-tuned on the same 72 episodes
  4. suggested replay videos for the slides

Usage (repo root):  python task4_eval/compare_runs.py
                    python task4_eval/compare_runs.py --runs base_model finetuned
"""

import argparse
import json
from pathlib import Path

LABELS = {
    "expert": "Expert (shortest path)",
    "random": "Random actions",
    "forward": "Always MoveAhead",
    "base_model": "Qwen3-VL-2B, untuned (prompting)",
    "finetuned": "Qwen3-VL-2B + LoRA (ours)",
}


def load(run_dir):
    f = run_dir / "episodes.jsonl"
    return [json.loads(l) for l in f.open(encoding="utf-8")] if f.exists() else None


def pct(x, n):
    return f"{100 * x / n:.1f}%" if n else "-"


def median(v):
    v = sorted(v)
    n = len(v)
    return (v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2) if n else float("nan")


def category(r):
    """One reason per failed episode, checked in this order."""
    if r["success_1_5"]:
        return "success"
    if r["stopped"]:
        return "said Done in the wrong place"
    if r["min_dist"] <= 1.5:
        return "reached the goal but never said Done"
    if r["blocked_moves"] >= 0.5 * r["steps"]:
        return "stuck against a wall / furniture"
    return "wandered without reaching the goal"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, default=Path("runs"))
    p.add_argument("--runs", nargs="*", default=list(LABELS))
    a = p.parse_args()

    runs = {name: load(a.root / name) for name in a.runs}
    missing = [k for k, v in runs.items() if v is None]
    runs = {k: v for k, v in runs.items() if v}
    out = ["# Task 4 · Closed-loop results (held-out scenes)", ""]
    if missing:
        out += [f"_Not found / not finished: {', '.join(missing)}_", ""]

    # 1. main table
    out += ["## 1. Main results", "",
            "| Policy | Episodes | Success @1.5 m | Success @2.0 m | Reached goal (oracle) | SPL | "
            "Stopped by itself | Median final dist | Mean steps | Blocked moves / ep | L-R flips / ep | s / step |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, rows in runs.items():
        n = len(rows)
        s = lambda k: sum(r[k] for r in rows)  # noqa: E731
        out.append(
            f"| {LABELS.get(name, name)} | {n} | **{pct(s('success_1_5'), n)}** | {pct(s('success_2_0'), n)} | "
            f"{pct(s('oracle_success_1_5'), n)} | {s('spl_1_5') / n:.3f} | {pct(s('stopped'), n)} | "
            f"{median([r['final_dist'] for r in rows]):.2f} m | {s('steps') / n:.1f} | "
            f"{s('blocked_moves') / n:.1f} | {s('left_right_flips') / n:.2f} | "
            f"{s('policy_s_per_step') / n + s('sim_s_per_step') / n:.2f} |")
    out += ["", "Success = the agent itself said `Done` within the distance of the goal object "
            "(`navgen.simenv.is_success`). Oracle = came within 1.5 m at some point. "
            "Episodes are capped at 50 steps; the longest expert path is 39.", ""]

    # 2. failure categories
    model_runs = [k for k in ("base_model", "finetuned") if k in runs] or \
                 [k for k in runs if k not in ("expert",)]
    out += ["## 2. Why episodes fail", "",
            "| Outcome | " + " | ".join(LABELS.get(k, k) for k in model_runs) + " |",
            "|---|" + "---|" * len(model_runs)]
    cats = ["success", "reached the goal but never said Done", "said Done in the wrong place",
            "stuck against a wall / furniture", "wandered without reaching the goal"]
    for c in cats:
        cells = []
        for k in model_runs:
            n = len(runs[k])
            m = sum(category(r) == c for r in runs[k])
            cells.append(f"{m} ({pct(m, n)})")
        out.append(f"| {c} | " + " | ".join(cells) + " |")
    out.append("")

    # 3. paired comparison
    if "base_model" in runs and "finetuned" in runs:
        b = {r["episode_id"]: r for r in runs["base_model"]}
        f = {r["episode_id"]: r for r in runs["finetuned"]}
        common = sorted(set(b) & set(f))
        closer = sum(f[e]["final_dist"] < b[e]["final_dist"] - 0.05 for e in common)
        farther = sum(f[e]["final_dist"] > b[e]["final_dist"] + 0.05 for e in common)
        out += ["## 3. Same episodes, untuned vs fine-tuned", "",
                f"On the {len(common)} episodes both models ran, the fine-tuned model ended **closer** to the goal "
                f"in {closer}, about the same (±5 cm) in {len(common) - closer - farther}, and farther in {farther}. "
                f"Median final distance: {median([b[e]['final_dist'] for e in common]):.2f} m → "
                f"{median([f[e]['final_dist'] for e in common]):.2f} m.", ""]
        # by room type
        rooms = sorted({f[e]["room_type"] for e in common})
        out += ["| Room | Episodes | Untuned success | Fine-tuned success | Fine-tuned reached goal |", "|---|---|---|---|---|"]
        for room in rooms:
            ids = [e for e in common if f[e]["room_type"] == room]
            out.append(f"| {room} | {len(ids)} | {sum(b[e]['success_1_5'] for e in ids)} | "
                       f"{sum(f[e]['success_1_5'] for e in ids)} | {sum(f[e]['oracle_success_1_5'] for e in ids)} |")
        out.append("")

    # 4. videos
    if "finetuned" in runs:
        fr = runs["finetuned"]
        picks = []
        ok = sorted([r for r in fr if r["success_1_5"]], key=lambda r: -r["expert_steps"])
        if ok:
            picks.append(("Clear success (longest successful path)", ok[0]))
        near = sorted([r for r in fr if category(r) == "reached the goal but never said Done"], key=lambda r: r["min_dist"])
        if near:
            picks.append(("Reached the goal but didn't stop", near[0]))
        early = [r for r in fr if category(r) == "said Done in the wrong place"]
        if early:
            picks.append(("Stopped in the wrong place", max(early, key=lambda r: r["final_dist"])))
        stuck = sorted([r for r in fr if category(r) == "stuck against a wall / furniture"], key=lambda r: -r["blocked_moves"])
        if stuck:
            picks.append(("Stuck against a wall", stuck[0]))
        out += ["## 4. Suggested replay videos", "", "| What it shows | Episode | Instruction | Video |", "|---|---|---|---|"]
        for what, r in picks:
            v = "success" if r["success_1_5"] else "fail"
            out.append(f"| {what} | {r['episode_id']} | {r['instruction']} | `runs/finetuned/videos/{r['episode_id']}_{v}.mp4` |")
        if picks and "base_model" in runs:
            e = picks[0][1]["episode_id"]
            bv = next((r for r in runs["base_model"] if r["episode_id"] == e), None)
            if bv:
                v = "success" if bv["success_1_5"] else "fail"
                out.append(f"| Same episode, untuned model (side-by-side) | {e} | {bv['instruction']} | "
                           f"`runs/base_model/videos/{e}_{v}.mp4` |")
        out.append("")

    text = "\n".join(out)
    (a.root / "comparison.md").write_text(text, encoding="utf-8")
    print(text)
    print(f"\nSaved to {a.root / 'comparison.md'}")


if __name__ == "__main__":
    main()
