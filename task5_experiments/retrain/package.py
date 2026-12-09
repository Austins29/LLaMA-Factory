"""Create a portable zip of the frozen training inputs after building the dataset."""
import argparse
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

from run import DATA, MODELS, ROOT, check


def package(dst):
    check(MODELS)
    manifests = [DATA / f"{name}.jsonl" for name in (*MODELS, "val")]
    images = set()
    for manifest in manifests:
        for row in manifest.read_bytes().splitlines():
            images.update(json.loads(row)["images"])
    files = [*manifests, ROOT / "retrain/run.py", ROOT / "retrain/README.md",
             ROOT / "dataset_improvement/results/checksums.json",
             ROOT.parent / "task3_train/accuracy.py", DATA / "heldout_ids.txt"]
    for model in MODELS:
        files.extend((ROOT / "training_configs").glob(f"{model}_*.yaml"))
    def member(path):
        return "Task5_training/" + path.relative_to(ROOT.parent).as_posix()
    registry = json.loads((DATA / "dataset_info.json").read_text())
    with ZipFile(dst, "x") as archive:
        for path in files:
            archive.write(path, member(path), compress_type=ZIP_DEFLATED)
        archive.writestr(member(DATA / "dataset_info.json"), json.dumps({
            "vln_" + n: registry["vln_" + n] for n in (*MODELS, "val")}, indent=2))
        for rel in sorted(images):
            archive.write(DATA / rel, member(DATA / rel), compress_type=ZIP_STORED)
    print(f"Packed {len(images)} images in {dst}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zip", type=Path)
    package(parser.parse_args().zip)
