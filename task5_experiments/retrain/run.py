"""Check and run the frozen stopping-label comparison from any directory."""
import argparse
import hashlib
import json
import platform
import shutil
import subprocess
import sys
import time
from collections import Counter
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "dataset"
MODELS = ("A_match_M5", "M5", "M0")
COUNTS = {"A_match_M5": (5774, 755, 872, 451), "M5": (5645, 678, 902, 627),
          "M0": (8088, 1049, 1220, 627)}
ACTIONS = ("MoveAhead", "RotateLeft", "RotateRight", "Done")


def check(models):
    from PIL import Image
    if not DATA.exists() and (ROOT / "build_dataset.py").is_file():
        subprocess.run([sys.executable, ROOT / "build_dataset.py"], cwd=ROOT, check=True)
    registry = json.loads((DATA / "dataset_info.json").read_text())
    hashes = json.loads((ROOT / "dataset_improvement/results/checksums.json").read_text())["manifests"]
    images = set()
    for name in [*models, "val"]:
        path = DATA / (name + ".jsonl")
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != hashes[name] or registry["vln_" + name]["file_name"] != path.name:
            raise ValueError(f"Manifest or registry mismatch: {name}")
        counts = Counter()
        for line in raw.splitlines():
            row = json.loads(line)
            counts[row["messages"][-1]["content"]] += 1
            images.update(row["images"])
        if name in COUNTS and tuple(counts[a] for a in ACTIONS) != COUNTS[name]:
            raise ValueError(f"Action counts changed: {name}")
        if name == "val" and sum(counts.values()) != 1658:
            raise ValueError("Validation size changed")
        print(name, sum(counts.values()), dict(counts), flush=True)
    for rel in sorted(images):
        with Image.open(DATA / rel) as im:
            if im.mode != "RGB" or im.size != (320, 320):
                raise ValueError(f"Invalid image: {rel}")
            im.verify()
    print(f"Verified {len(images)} distinct training/validation images.", flush=True)


def invoke(cli, name, stage):
    out = ROOT / "outputs" / name
    dest = out if stage == "train" else out / "predict_val"
    log = ROOT / "runs" / "retrain" / name
    log.mkdir(parents=True, exist_ok=True)
    receipt = log / (stage + ".json")
    expected = (["adapter_config.json", "adapter_model.safetensors", "train_results.json"]
                if stage == "train" else ["generated_predictions.jsonl"])
    if receipt.exists() and all((dest / f).is_file() for f in expected):
        print(f"Already complete: {name} {stage}", flush=True)
        return
    if dest.exists() and any(dest.iterdir()):
        raise SystemExit(f"Incomplete or untracked output at {dest}. Move it aside before retrying.")
    cfg = ROOT / "training_configs" / f"{name}_{stage}.yaml"
    gpu_log = log / (stage + "_gpu.csv")
    smi = shutil.which("nvidia-smi")
    start = time.monotonic()
    print(f"Running {name} {stage}; log: {log}", flush=True)
    with gpu_log.open("w") as gpu, (log / (stage + ".log")).open("w", encoding="utf-8") as stream:
        monitor = subprocess.Popen([smi, "--query-gpu=index,memory.used", "--format=csv,noheader,nounits",
                                    "-l", "1"], stdout=gpu, stderr=subprocess.DEVNULL) if smi else None
        try:
            subprocess.run([cli, "train", str(cfg)], cwd=ROOT, stdout=stream,
                           stderr=subprocess.STDOUT, check=True)
        finally:
            if monitor:
                monitor.terminate()
                monitor.wait()
    if not all((dest / f).is_file() for f in expected):
        raise RuntimeError(f"Missing {stage} products in {dest}")
    if stage == "predict":
        with (dest / expected[0]).open(encoding="utf-8") as f:
            if sum(1 for line in f if line.strip()) != 1658:
                raise RuntimeError("Incomplete validation predictions")
    peaks = {}
    for line in gpu_log.read_text().splitlines():
        fields = [x.strip() for x in line.split(",")]
        if len(fields) == 2 and fields[1].isdigit():
            peaks[fields[0]] = max(peaks.get(fields[0], 0), int(fields[1]))
    receipt.write_text(json.dumps({"seconds": round(time.monotonic()-start, 2),
        "peak_device_memory_MiB": peaks, "python": platform.python_version(),
        "packages": {p: metadata.version(p) for p in ("torch", "transformers", "peft", "llamafactory")},
        "config_sha256": hashlib.sha256(cfg.read_bytes()).hexdigest()}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("check", "run"))
    parser.add_argument("--models", choices=MODELS, nargs="+", default=MODELS)
    args = parser.parse_args()
    check(args.models)
    if args.command == "check":
        return
    cli = shutil.which("llamafactory-cli")
    if not cli:
        raise SystemExit("Activate the Task 3 LLaMA-Factory training environment.")
    import torch
    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise SystemExit("Expose one BF16-capable CUDA GPU via CUDA_VISIBLE_DEVICES.")
    for name in args.models:
        for stage in ("train", "predict"):
            invoke(cli, name, stage)
        subprocess.run([sys.executable, ROOT.parent / "task3_train/accuracy.py",
                        ROOT / "outputs" / name / "predict_val/generated_predictions.jsonl"], check=True)


if __name__ == "__main__":
    main()
