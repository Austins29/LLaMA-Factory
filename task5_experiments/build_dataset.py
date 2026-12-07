"""Rebuild the published 320px H4 experiments from the repository alone."""
import argparse
import csv
import gzip
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RESULTS = HERE / "dataset_improvement/results"
RECOVERY = HERE / "dataset_improvement/recovery_frames"
sys.path.insert(0, str(ROOT / "task2_vln"))
from navigation_prompt import ACTIONS, user_prompt
from prepare_dataset import registry_entry


def require(condition, message):
    if not condition:
        raise ValueError(message)


def reference_data():
    eps = {}
    scenes = {}
    for line in (HERE / "dataset_analysis/candidate.jsonl").read_text().splitlines():
        row = json.loads(line)
        ep = json.loads((ROOT / "data" / row["json"]).read_text())
        k = row["episode_id"]
        require(k not in eps and k == ep["episode_id"] and not ep["teleports_used"], k)
        require(scenes.setdefault(ep["scene"], ep["split"]) == ep["split"] == row["split"], k)
        require(len(ep["frames"]) == len(ep["labels"]) == row["num_samples"], k)
        eps[k] = ep
    require(len(scenes) == 118 and len(eps) == 859, "Candidate snapshot changed")
    return eps


def build(out, check_only=False):
    eps = reference_data()
    hashes = json.loads((RESULTS / "checksums.json").read_text())
    with (RESULTS / "variants.csv").open() as f:
        counts = {r["name"]: int(r["train"]) for r in csv.DictReader(f)}
    counts.update(val=1658, test=1117, heldout=1241)
    lines = defaultdict(list)
    used = set()

    def add(name, parent, src, i, hist, label):
        ep = eps[parent]
        split = name if name in ("val", "test", "heldout") else "train"
        require(ep["split"] == split and len(hist) <= 4 and label in ACTIONS, parent)
        if src in eps:
            require(eps[src]["split"] == split and eps[src]["scene"] == ep["scene"], src)
            require(0 <= i < len(eps[src]["frames"]), src)
        else:
            require(split == "train" and f"{src}/{i:03d}.png" in hashes["images"], src)
        image = f"frames/{src}/{i:03d}.png"
        used.add(image)
        record = {"messages": [{"role": "user", "content": user_prompt(ep["instruction"], hist, 4)},
                               {"role": "assistant", "content": label}], "images": [image]}
        lines[name].append(json.dumps(record, separators=(",", ":")) + "\n")

    with gzip.open(RESULTS / "training_index.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            add(r["experiment"], r["parent"], r["source"], r["index"], r["history"], r["label"])
    for k, ep in eps.items():
        if ep["split"] != "train":
            for i, label in enumerate(ep["labels"]):
                add(ep["split"], k, k, i, ep["labels"][max(0, i-4):i], label)
    require(set(lines) == set(counts) == set(hashes["manifests"]), "Experiment list changed")
    require(len(used) == 15295, "Unexpected image count")
    stage = out.with_name(out.name + ".staging")
    if not check_only:
        if out.exists() or stage.exists():
            raise FileExistsError(f"Use an unused destination or inspect {stage} and {out} first")
        stage.mkdir(parents=True)

    def put(name, data):
        if not check_only:
            target = stage / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)

    for name, n in counts.items():
        data = "".join(lines[name]).encode()
        require(len(lines[name]) == n and hashlib.sha256(data).hexdigest() == hashes["manifests"][name], name)
        put(name + ".jsonl", data)
        print(name, n, flush=True)
    for split in ("val", "test", "heldout"):
        put(split + "_ids.txt", "".join(k+"\n" for k,e in eps.items() if e["split"] == split).encode())
    registry = {"vln_" + k: registry_entry(k + ".jsonl") for k in counts}
    put("dataset_info.json", json.dumps(registry, indent=2).encode())
    for rel, digest in hashes["images"].items():
        data = (RECOVERY / rel).read_bytes()
        require(hashlib.sha256(data).hexdigest() == digest, rel)
        put("frames/" + rel, data)
    for k, ep in eps.items():
        for i, frame in enumerate(ep["frames"]):
            rel = f"frames/{k}/{i:03d}.png"
            src = ROOT / "data" / frame["file"]
            require(src.is_file() and rel in used, rel)
            if check_only:
                continue
            dst = stage / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            with Image.open(src) as im:
                require(im.mode == "RGB" and im.size == (448,448), rel)
                im.resize((320,320), Image.Resampling.BICUBIC).save(dst, compress_level=2)
    if not check_only:
        stage.rename(out)
    print("Verified 11 manifests, 15,000 source paths and 295 recovery image hashes.")
    if not check_only:
        print("Dataset built at", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=HERE / "dataset")
    p.add_argument("--check-only", action="store_true", help="Check indexes and input paths without writing images")
    a = p.parse_args()
    build(a.out.resolve(), a.check_only)
