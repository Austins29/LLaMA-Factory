"""Verify the exported multimodal dataset against the original Task 1 archive."""

import argparse
import io
import json
import re
import sys
import zipfile
from collections import Counter
from pathlib import Path

from PIL import Image


SPLITS = ("train", "val", "test", "heldout")
ACTIONS = ("MoveAhead", "RotateLeft", "RotateRight", "Done")


def check_registry(root):
    registry = json.loads((root / "dataset_info.json").read_text(encoding="utf-8"))
    for split in SPLITS:
        filename = f"{split}.jsonl"
        matches = [entry for entry in registry.values() if entry.get("file_name") == filename]
        if len(matches) != 1:
            raise ValueError(f"dataset_info.json must register {filename} exactly once")
        entry = matches[0]
        if entry.get("formatting") != "sharegpt":
            raise ValueError(f"{filename}: registry formatting must be sharegpt")
        for field, required in (
            ("columns", {"messages": "messages", "images": "images"}),
            ("tags", {"role_tag": "role", "content_tag": "content",
                      "user_tag": "user", "assistant_tag": "assistant"}),
        ):
            if not required.items() <= entry.get(field, {}).items():
                raise ValueError(f"{filename}: unexpected registry {field}: {entry.get(field)}")


def expected_rows(archive, history):
    rows = {}
    scene_splits = {}
    episode_ids = set()
    for name in archive.namelist():
        match = re.fullmatch(r"data_v4/episodes/([^/]+)/([A-Za-z0-9_]+)\.json", name)
        if not match:
            continue
        split, episode_id = match.groups()
        episode = json.loads(archive.read(name))
        if (split not in SPLITS or episode["split"] != split
                or episode["episode_id"] != episode_id or episode_id in episode_ids):
            raise ValueError(f"Unexpected split, inconsistent or duplicate episode ID: {name}")
        episode_ids.add(episode_id)
        scene = episode["scene"]
        if scene_splits.setdefault(scene, split) != split:
            raise ValueError(f"Scene {scene} occurs in both {scene_splits[scene]} and {split}")
        labels = episode["labels"]
        frames = episode["frames"]
        if not frames or len(labels) != len(frames) or episode["num_frames"] != len(labels):
            raise ValueError(f"{name}: labels and frames do not align")
        if labels[-1] != "Done" or labels.count("Done") != 1:
            raise ValueError(f"{name}: expected a single terminal Done")
        for step, (frame, label) in enumerate(zip(frames, labels)):
            image = f"frames/{episode_id}/{step:03d}.jpg"
            if frame["step"] != step or frame["file"] != image or label not in ACTIONS:
                raise ValueError(f"{name}: inconsistent source frame or action at step {step}")
            past = labels[max(0, step - history):step]
            prompt = (
                f"<image>\nGoal: {episode['instruction']}\n"
                f"Recent actions (oldest first): {', '.join(past) or 'none'}\n"
                "Choose exactly one action: MoveAhead, RotateLeft, RotateRight, Done. "
                "Reply with the action only."
            )
            rows[image] = (split, prompt, label)
    if set(scene_splits.values()) != set(SPLITS):
        raise ValueError("Archive lacks episode records for one or more required splits")
    return rows


def check_image(archive, root, image):
    exported = (root / image).read_bytes()
    if archive.read("data_v4/" + image) != exported:
        raise ValueError(f"{image}: JPEG bytes differ from Task 1")
    with Image.open(io.BytesIO(exported)) as frame:
        if (frame.format, frame.mode, frame.size) != ("JPEG", "RGB", (448, 448)):
            raise ValueError(f"{image}: expected a 448 x 448 RGB JPEG")
        frame.load()


def verify(source, root, history):
    check_registry(root)
    counts = Counter()
    seen = set()
    with zipfile.ZipFile(source) as archive:
        expected = expected_rows(archive, history)
        for split in SPLITS:
            datafile = root / f"{split}.jsonl"
            with datafile.open(encoding="utf-8") as stream:
                for line_number, line in enumerate(stream, 1):
                    location = f"{datafile.name} line {line_number}"
                    try:
                        row = json.loads(line)
                        images = row["images"]
                        if not isinstance(images, list) or len(images) != 1:
                            raise ValueError("expected one image in images")
                        image = images[0]
                        if image not in expected or image in seen:
                            raise ValueError(f"unexpected or repeated image: {image}")
                        source_split, prompt, label = expected[image]
                        if split != source_split:
                            raise ValueError(f"{image} belongs to split {source_split}")
                        messages = [{"role": "user", "content": prompt},
                                    {"role": "assistant", "content": label}]
                        if row["messages"] != messages:
                            raise ValueError(f"{image}: prompt, causal history, roles or action differ from source")
                        check_image(archive, root, image)
                    except (KeyError, TypeError, ValueError, OSError, zipfile.BadZipFile) as exc:
                        raise ValueError(f"{location}: {exc}") from exc
                    seen.add(image)
                    counts[split] += 1
        missing = expected.keys() - seen
        if missing:
            raise ValueError(f"{len(missing)} missing decisions, e.g. {min(missing)}")
    return dict(counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Task 1 data_v4.zip")
    parser.add_argument("root", type=Path, nargs="?", default=Path(__file__).resolve().parent,
                        help="package directory containing dataset_info.json and the JPEGs")
    parser.add_argument("--history", type=int, default=4, help="exported action history length")
    args = parser.parse_args()
    if args.history < 0:
        parser.error("--history must be nonnegative")
    try:
        counts = verify(args.archive, args.root, args.history)
    except (ValueError, TypeError, KeyError, OSError, zipfile.BadZipFile) as exc:
        sys.exit(f"Verification failed: {exc}")
    print(f"Verified {sum(counts.values())} decisions and decoded all images: {counts}")


if __name__ == "__main__":
    main()
