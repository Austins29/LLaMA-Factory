"""Build the public EB-Nav training supplement from pinned upstream files."""

import argparse
import hashlib
import io
import json
import os
import tempfile
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image
from navigation_prompt import user_prompt


HF_REV = "c8e0ed66aa62432267ba19f59d87fe9724c18f45"
GH_REV = "9be4e980e9cd6bcb38373cd4aab7c32724bdd401"
MULTI_SHA = "c620e62e13e709592c5c5b57d8d38aeea02e7b89d39080033540e4cc46d29014"
BASE_SHA = "6b575621a6b15e90e1040dd86d661a5e1ee70134f42fd7f3d61706347449c55a"
ACTION_NAMES = ("MoveAhead", "MoveBack", "MoveRight", "MoveLeft", "RotateRight",
                "RotateLeft", "LookUp", "LookDown")
COMPATIBLE = {"MoveAhead", "RotateLeft", "RotateRight"}


def pinned_json(path, digest):
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != digest:
        raise ValueError(f"Unexpected source version: {path}")
    return json.loads(content)


def jsonl(path, rows):
    with path.open("w", encoding="utf-8", newline="\n") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")


def collect(multi, base, team_manifest):
    episodes = pinned_json(multi, MULTI_SHA)
    tasks = pinned_json(base, BASE_SHA)["tasks"]
    scenes = {}
    for line in team_manifest.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if scenes.setdefault(row["scene"], row["split"]) != row["split"]:
            raise ValueError(f"Overlapping team scene: {row['scene']}")
    counts = Counter(source_trajectories=len(episodes))
    traces, candidates = [], []
    for ep in episodes:
        if ep["eval_set"] != "base":
            continue
        counts["base_trajectories"] += 1
        model, eid = ep["model_name"], int(ep["episode_id"])
        if not 1 <= eid <= len(tasks):
            raise ValueError(f"Unmatched base task {eid}")
        task = tasks[eid - 1]
        if ep["instruction"] != task["instruction"]:
            raise ValueError(f"Instruction mismatch for base task {eid}")
        if scenes.get(task["scene"]) != "train":
            continue
        counts["base_on_team_train_scenes"] += 1
        if ep["success"] != 1:
            continue
        counts["successful_trajectories"] += 1
        common = dict(model=model, eval_set="base", task_id=eid, scene=task["scene"],
                      instruction=ep["instruction"])
        steps, history = [], []
        pitch = task["agentPose"]["horizon"]
        stem = f"images/{model}/base/episode_{eid}/episode_{eid}_step_"
        for plan in ep["trajectory"]:
            before = plan["input_image_path"]
            for step in plan["executable_plan"]:
                i = len(steps) + 1
                after = step["img_path"]
                if (i != step["step_id"] or before != f"{stem}{i-1}.png"
                        or after != f"{stem}{i}.png"):
                    raise ValueError(f"Observation/action mismatch: {model}, task {eid}, step {i}")
                action_id, source_action = step["action"]
                if action_id not in range(len(ACTION_NAMES)):
                    raise ValueError(f"Unexpected source action {action_id}")
                action = ACTION_NAMES[action_id]
                ok = bool(step["action_success"])
                steps.append(dict(step_id=i, pre_image=before, post_image=after,
                                  action_id=action_id, source_action=source_action, action=action, success=ok))
                recent = history[-4:]
                if ok and action in COMPATIBLE and pitch == 0 and all(a in COMPATIBLE for a in recent):
                    candidates.append(dict(**common, step_id=i, pre_image=before,
                                           history=list(recent), action=action))
                # None marks a failed attempt in the actual recent history.
                history.append(action if ok else None)
                if ok and action == "LookUp":
                    pitch -= 30
                if ok and action == "LookDown":
                    pitch += 30
                before = after
        traces.append(dict(**common, success=True, start_pose=task["agentPose"],
                           goal_object_id=task["targetObjectIds"], goal_position=task["target_position"],
                           steps=steps))
    counts["source_steps_in_successful_trajectories"] = sum(len(t["steps"]) for t in traces)
    counts["compatible_decisions_before_deduplication"] = len(candidates)
    return traces, candidates, counts


def build(multi, base, images, manifest, out):
    traces, candidates, counts = collect(multi, base, manifest)
    groups = defaultdict(list)
    with zipfile.ZipFile(images) as archive:
        for row in candidates:
            raw = archive.read(row["pre_image"])
            with Image.open(io.BytesIO(raw)) as img:
                if img.format != "PNG":
                    raise ValueError(f"Expected a PNG in {row['pre_image']}")
                pixels = img.convert("RGB")
                digest = hashlib.sha256(f"{pixels.size}:RGB:".encode() + pixels.tobytes()).hexdigest()
            row["png_sha256"] = hashlib.sha256(raw).hexdigest()
            row["pixel_sha256"] = digest
            groups[(digest, row["instruction"], tuple(row["history"]))].append(row)
        (out / "images").mkdir()
        rows, lineage = [], []
        for (digest, goal, history), entries in groups.items():
            if len({r["action"] for r in entries}) > 1:
                counts["conflicting_input_groups_removed"] += 1
                counts["decisions_removed_for_conflict"] += len(entries)
                for r in entries:
                    lineage.append(dict(**r, status="label_conflict", training_row=None))
                continue
            first = entries[0]
            rel = f"images/{digest}.png"
            if not (out / rel).exists():
                (out / rel).write_bytes(archive.read(first["pre_image"]))
            index = len(rows) + 1
            counts["duplicate_decisions_collapsed"] += len(entries) - 1
            rows.append({"messages": [{"role": "user", "content": user_prompt(goal, history)},
                                      {"role": "assistant", "content": first["action"]}],
                         "images": ["ebnav/" + rel]})
            for n, r in enumerate(entries):
                lineage.append(dict(**r, status="duplicate" if n else "used", training_row=index))
    if not rows:
        raise ValueError("No usable training examples")
    jsonl(out / "train.jsonl", rows)
    jsonl(out / "trajectories.jsonl", traces)
    jsonl(out / "decision_index.jsonl", lineage)
    used = [r for r in lineage if r["status"] == "used"]
    report = dict(counts, exported_decisions=len(rows), unique_images=len(set(r["images"][0] for r in rows)),
                  used_scene_count=len({r["scene"] for r in used}),
                  unique_base_tasks_used=len({r["task_id"] for r in used}),
                  representative_trajectories=len({(r["task_id"],r["model"]) for r in used}),
                  decisions_by_scene=Counter(r["scene"] for r in used),
                  decisions_by_action=Counter(r["action"] for r in used),
                  representative_decisions_by_model=Counter(r["model"] for r in used),
                  huggingface_revision=HF_REV, github_revision=GH_REV,
                  multi_step_json_sha256=MULTI_SHA, base_scene_table_sha256=BASE_SHA)
    (out / "statistics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("multi_step_json", "base_json", "images_zip", "team_manifest", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--register", action="store_true",
                        help="also register ebnav/train.jsonl in the containing team dataset")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new output directory.")
    if args.register:
        registry_path = args.output.parent / "dataset_info.json"
        if args.output.name != "ebnav" or not registry_path.is_file():
            parser.error("--register expects OUTPUT to be the ebnav subdirectory of a team dataset")
        team_root = registry_path.parent
        if (args.team_manifest.resolve() != (team_root / "episode_manifest.jsonl").resolve()
                or json.loads((team_root / "statistics.json").read_bytes())["history_length"] != 4):
            parser.error("--register requires the target dataset's own manifest and history length 4")
        registry = json.loads(registry_path.read_text(encoding="utf-8"))
        entry = dict(registry["vln_train"], file_name="ebnav/train.jsonl")
        if registry.get("vln_ebnav_train", entry) != entry:
            parser.error("Conflicting vln_ebnav_train entry")
        registry["vln_ebnav_train"] = entry
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        staged = Path(tmp) / "ebnav"
        staged.mkdir()
        report = build(args.multi_step_json, args.base_json, args.images_zip, args.team_manifest, staged)
        staged.rename(args.output)
        if args.register:
            temp_registry = Path(tmp) / "registry.json"
            temp_registry.write_text(json.dumps(registry, indent=2) + "\n", encoding="utf-8")
            os.replace(temp_registry, registry_path)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
