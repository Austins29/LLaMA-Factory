"""Verify the EB-Nav supplement in an extracted Task 2 package, without network access."""

import argparse
import hashlib
import io
import json
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image
from navigation_prompt import user_prompt


def records(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def require(value, message):
    if not value:
        raise ValueError(message)


def verify(root):
    sub = root / "ebnav"
    reports = json.loads((sub / "statistics.json").read_bytes())
    registry = json.loads((root / "dataset_info.json").read_bytes())
    require(registry["vln_ebnav_train"] == dict(registry["vln_train"], file_name="ebnav/train.jsonl"),
            "Incorrect ShareGPT registry entry")
    team = records(root / "episode_manifest.jsonl")
    train = {r["scene"] for r in team if r["split"] == "train"}
    reserved = {r["scene"] for r in team if r["split"] != "train"}
    allowed = {0: "MoveAhead", 4: "RotateRight", 5: "RotateLeft"}
    eligible = {}
    trace_keys = set()
    traces = records(sub / "trajectories.jsonl")
    for t in traces:
        key = t["model"], t["task_id"]
        require(key not in trace_keys and t["eval_set"] == "base" and t["success"] is True
                and t["scene"] in train - reserved, f"Ineligible or duplicate trajectory {key}")
        trace_keys.add(key)
        steps = t["steps"]
        pitch = t["start_pose"]["horizon"]
        for i, s in enumerate(steps):
            before = f"images/{key[0]}/base/episode_{key[1]}/episode_{key[1]}_step_"
            require(s["step_id"] == i+1 and s["pre_image"] == f"{before}{i}.png"
                    and s["post_image"] == f"{before}{i+1}.png", f"Misaligned frame at {key}, {i+1}")
            recent = steps[max(0, i-4):i]
            if pitch == 0 and all(x["success"] and x["action_id"] in allowed for x in recent+[s]):
                history = [allowed[x["action_id"]] for x in recent]
                eligible[key+(i+1,)] = (s["pre_image"], history, allowed[s["action_id"]],
                                           t["scene"], t["instruction"])
            if s["success"]:
                pitch += {6: -30, 7: 30}.get(s["action_id"], 0)

    rows = records(sub / "train.jsonl")
    lineage = records(sub / "decision_index.jsonl")
    seen, representatives, unique_inputs = set(), set(), set()
    image_hashes, groups, actions = {}, defaultdict(list), Counter()
    for item in lineage:
        key = item["model"], item["task_id"], item["step_id"]
        require(key in eligible and key not in seen, f"Unexpected source step {key}")
        seen.add(key)
        observed = tuple(item[f] for f in ("pre_image", "history", "action", "scene", "instruction"))
        require(observed == eligible[key], f"History, scene or label disagrees with source trace {key}")
        group_key = item["pixel_sha256"], item["instruction"], tuple(item["history"])
        groups[group_key].append(item)
        if item["status"] == "label_conflict":
            require(item["training_row"] is None, f"Conflicting label retained at {key}")
            continue
        n = item["training_row"]
        require(isinstance(n, int) and 1 <= n <= len(rows), f"Invalid training row {key}")
        row = rows[n-1]
        rel, = row["images"]
        require(rel == f"ebnav/images/{item['pixel_sha256']}.png", f"Wrong image link at {key}")
        require(row["messages"] == [
            {"role": "user", "content": user_prompt(item["instruction"], item["history"])},
            {"role": "assistant", "content": item["action"]}], f"Wrong prompt or answer at {key}")
        if rel not in image_hashes:
            raw = (root / rel).read_bytes()
            with Image.open(io.BytesIO(raw)) as im:
                require(im.format == "PNG", f"Unexpected image format {rel}")
                rgb = im.convert("RGB")
                pixel_hash = hashlib.sha256(f"{rgb.size}:RGB:".encode()+rgb.tobytes()).hexdigest()
            require(pixel_hash == item["pixel_sha256"], f"Incorrect decoded image at {rel}")
            image_hashes[rel] = hashlib.sha256(raw).hexdigest()
        if item["status"] == "used":
            require(n not in representatives and group_key not in unique_inputs, "Duplicate output")
            representatives.add(n)
            unique_inputs.add(group_key)
            actions[item["action"]] += 1
        else:
            require(item["status"] == "duplicate", f"Unknown status at {key}")
    for entries in groups.values():
        statuses = Counter(e["status"] for e in entries)
        if len({e["action"] for e in entries}) > 1:
            require(statuses == {"label_conflict": len(entries)}, "Unresolved conflicting labels")
        else:
            require(statuses["used"] == 1 and statuses["duplicate"] == len(entries)-1
                    and len({e["training_row"] for e in entries}) == 1, "Bad deduplication")
    source_hashes = defaultdict(set)
    for item in lineage:
        source_hashes[item["pixel_sha256"]].add(item["png_sha256"])
    for rel, digest in image_hashes.items():
        require(digest in source_hashes[Path(rel).stem], f"PNG differs from source bytes: {rel}")
    require(seen == set(eligible) and len(representatives) == len(rows), "Missing decisions")
    require({f.name for f in (sub / "images").iterdir()} == {Path(k).name for k in image_hashes},
            "Unexpected or missing local media")
    require(len(traces) == reports["successful_trajectories"] and
            sum(len(t["steps"]) for t in traces) == reports["source_steps_in_successful_trajectories"] and
            len(rows) == reports["exported_decisions"] and len(image_hashes) == reports["unique_images"]
            and len(eligible) == reports["compatible_decisions_before_deduplication"]
            and actions == reports["decisions_by_action"], "Statistics mismatch")
    print(f"Verified {len(traces)} source trajectories, {len(rows)} training rows, "
          f"{len(image_hashes)} decoded PNGs and zero reserved scenes.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path, default=Path(__file__).resolve().parent)
    verify(parser.parse_args().root)
