"""Collect every run in saves/ into one table for the report.

Usage: python summarize_runs.py
Writes results.csv and results.md in this folder.

Per training run: hyperparameters, final train loss, best/final val loss,
wall time, throughput, peak GPU memory (raw and minus the idle baseline).
Per prediction folder: accuracy, invalid-output rate, inference time and memory.
"""

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SAVES = ROOT / "saves"


def load_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return {}


def peak_mem(folder):
    """Peak memory.used (MiB) from the nvidia-smi log, or None."""
    try:
        values = []
        for line in (folder / "gpu_mem.csv").read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 2 and parts[1].isdigit():
                values.append(int(parts[1]))
        return max(values) if values else None
    except OSError:
        return None


def base_hparams():
    """Read the few base-config values we report, without needing PyYAML."""
    keys = {"learning_rate", "lora_rank", "lora_alpha", "num_train_epochs",
            "per_device_train_batch_size", "gradient_accumulation_steps", "max_samples"}
    values = {}
    for line in (ROOT / "configs" / "train_base.yaml").read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if ":" in line:
            k, v = (s.strip() for s in line.split(":", 1))
            if k in keys:
                values[k] = v
    return values


def train_row(folder, base):
    info = load_json(folder / "run_info.json")
    hp = dict(base)
    for item in info.get("overrides") or []:
        if "=" in item:
            k, v = item.split("=", 1)
            hp[k] = v
    results = load_json(folder / "all_results.json")
    state = load_json(folder / "trainer_state.json")
    evals = [e["eval_loss"] for e in state.get("log_history", []) if "eval_loss" in e]
    peak = peak_mem(folder)
    idle = info.get("idle_mem_mib")
    return {
        "run": folder.name,
        "status": "ok" if info.get("exit_code") == 0 else f"exit {info.get('exit_code', '?')}",
        "lr": hp.get("learning_rate"),
        "lora_rank": hp.get("lora_rank"),
        "epochs": hp.get("num_train_epochs"),
        "max_samples": hp.get("max_samples", "all"),
        "train_loss": round(results["train_loss"], 4) if "train_loss" in results else None,
        "best_val_loss": round(min(evals), 4) if evals else None,
        "final_val_loss": round(evals[-1], 4) if evals else None,
        "train_min": round(info["wall_seconds"] / 60, 1) if "wall_seconds" in info else None,
        "samples_per_s": round(results["train_samples_per_second"], 2) if "train_samples_per_second" in results else None,
        "peak_mem_mib": peak,
        "peak_minus_idle_mib": peak - idle if peak is not None and idle is not None else None,
    }


def predict_row(folder):
    info = load_json(folder / "run_info.json")
    acc = load_json(folder / "accuracy.json")
    peak = peak_mem(folder)
    idle = info.get("idle_mem_mib")
    n = acc.get("samples")
    secs = info.get("wall_seconds")
    recall = acc.get("per_class_recall", {})
    return {
        "run": folder.parent.name,
        "split": info.get("split", folder.name.replace("predict_", "")),
        "samples": n,
        "accuracy": acc.get("accuracy"),
        "invalid_rate": acc.get("invalid_rate"),
        **{f"recall_{a}": (recall.get(a) or {}).get("recall")
           for a in ("MoveAhead", "RotateLeft", "RotateRight", "Done")},
        "total_s": secs,
        "ms_per_sample": round(1000 * secs / n, 1) if secs and n else None,
        "peak_mem_mib": peak,
        "peak_minus_idle_mib": peak - idle if peak is not None and idle is not None else None,
    }


def write(rows, stem, title):
    if not rows:
        return ""
    cols = list(rows[0])
    with (ROOT / f"{stem}.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    fmt = lambda v: "-" if v is None else str(v)
    lines = [f"## {title}", "", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(fmt(r[c]) for c in cols) + " |" for r in rows]
    return "\n".join(lines) + "\n"


def main():
    if not SAVES.exists():
        print("No saves/ folder yet - run a training first.")
        return
    base = base_hparams()
    train_rows, pred_rows = [], []
    for folder in sorted(p for p in SAVES.iterdir() if p.is_dir()):
        if (folder / "run_info.json").exists():
            train_rows.append(train_row(folder, base))
        for pred in sorted(folder.glob("predict_*")):
            if (pred / "run_info.json").exists():
                pred_rows.append(predict_row(pred))
    md = write(train_rows, "results_train", "Training runs")
    md += "\n" + write(pred_rows, "results_predict", "Offline action prediction")
    (ROOT / "results.md").write_text(md, encoding="utf-8")
    print(md)
    print("Saved results.md, results_train.csv, results_predict.csv")


if __name__ == "__main__":
    main()
