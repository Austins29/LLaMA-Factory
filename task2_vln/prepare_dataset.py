"""Convert Task 1 data_v4.zip to a portable LLaMA-Factory multimodal SFT dataset."""

import argparse
import hashlib
import json
import re
import tempfile
import zipfile
from contextlib import ExitStack
from pathlib import Path

from navigation_prompt import ACTIONS, user_prompt
from summarize import summarize


SPLITS = ("train", "val", "test", "heldout")
ROOT = "data_v4/"


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def json_line(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n"


def registry_entry(filename):
    return {
        "file_name": filename,
        "formatting": "sharegpt",
        "columns": {"messages": "messages", "images": "images"},
        "tags": {"role_tag": "role", "content_tag": "content",
                 "user_tag": "user", "assistant_tag": "assistant"},
    }


def read_episodes(archive):
    members = archive.namelist()
    if len(set(members)) != len(members):
        raise ValueError("Repeated member in source ZIP")
    episodes, ids, scenes, frame_files, episode_files = [], set(), {}, set(), set()
    with archive.open(ROOT + "episodes.jsonl") as index:
        for line in index:
            summary = json.loads(line)
            split, eid = summary["split"], summary["episode_id"]
            if split not in SPLITS or not re.fullmatch(r"fp\d+_\d+", eid) or eid in ids:
                raise ValueError(f"Invalid or duplicate episode: {split}/{eid}")
            ids.add(eid)
            filename = f"episodes/{split}/{eid}.json"
            if summary["json"] != filename:
                raise ValueError(f"{eid}: inconsistent index path")
            episode_files.add(ROOT + filename)
            ep = json.loads(archive.read(ROOT + filename))
            for key in ("split", "episode_id", "scene", "instruction", "goal_object_type"):
                if ep[key] != summary[key]:
                    raise ValueError(f"{eid}: index disagrees with episode field {key}")
            if scenes.setdefault(ep["scene"], split) != split:
                raise ValueError(f"Scene shared between splits: {ep['scene']}")
            labels, frames = ep["labels"], ep["frames"]
            if not (len(labels) == len(frames) == ep["num_frames"] == summary["num_samples"]):
                raise ValueError(f"{eid}: mismatched number of frames and actions")
            if (not ep["success"] or not ep["instruction"].strip() or not labels
                    or set(labels).difference(ACTIONS) or labels[-1] != "Done"
                    or labels.count("Done") != 1):
                raise ValueError(f"{eid}: invalid demonstration")
            for step, frame in enumerate(frames):
                image = f"frames/{eid}/{step:03d}.jpg"
                if frame["file"] != image or frame["step"] != step:
                    raise ValueError(f"{eid}: invalid frame at step {step}")
                frame_files.add(ROOT + image)
            episodes.append(ep)
    if set(scenes.values()) != set(SPLITS):
        raise ValueError("One or more splits are missing")
    if frame_files != {n for n in members if n.startswith(ROOT + "frames/") and n.endswith(".jpg")}:
        raise ValueError("Referenced frames differ from the image inventory")
    if episode_files != {n for n in members if n.startswith(ROOT + "episodes/") and n.endswith(".json")}:
        raise ValueError("Index differs from the episode inventory")
    return episodes


def convert(source, out, history):
    with zipfile.ZipFile(source) as archive, ExitStack() as stack:
        episodes = read_episodes(archive)
        streams = {
            s: stack.enter_context((out / f"{s}.jsonl").open("w", encoding="utf-8", newline="\n"))
            for s in SPLITS
        }
        manifest = stack.enter_context((out / "episode_manifest.jsonl").open("w", encoding="utf-8", newline="\n"))
        for ep in episodes:
            eid = ep["episode_id"]
            (out / "frames" / eid).mkdir(parents=True)
            # Simulator reset/goal metadata is for evaluation and does not enter the prompt.
            manifest.write(json_line({k: v for k, v in ep.items() if k not in ("labels", "frames")}))
            for i, (frame, action) in enumerate(zip(ep["frames"], ep["labels"])):
                image = frame["file"]
                (out / image).write_bytes(archive.read(ROOT + image))
                streams[ep["split"]].write(json_line({
                    "messages": [
                        {"role": "user", "content": user_prompt(ep["instruction"], ep["labels"][:i], history)},
                        {"role": "assistant", "content": action},
                    ],
                    "images": [image],
                }))
    stats = summarize(episodes)
    with source.open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    stats["source"] = {"file": source.name, "sha256": digest.hexdigest()}
    stats["history_length"] = history
    write_json(out / "statistics.json", stats)
    write_json(out / "dataset_info.json", {f"vln_{s}": registry_entry(f"{s}.jsonl") for s in SPLITS})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path, help="new directory for the export")
    parser.add_argument("--history", type=int, default=4, help="maximum number of previous actions")
    args = parser.parse_args()
    if args.history < 0 or args.output.exists():
        parser.error("Use a nonnegative history length and a new output directory.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temporary:
        staged = Path(temporary) / "dataset"
        staged.mkdir()
        convert(args.archive, staged, args.history)
        staged.rename(args.output)
    print(f"Created {args.output} with history length {args.history}")


if __name__ == "__main__":
    main()
