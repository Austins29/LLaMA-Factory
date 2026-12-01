"""Action accuracy from LLaMA-Factory's generated_predictions.jsonl.

Usage: python accuracy.py saves/<run>/predict_<split>/generated_predictions.jsonl
Writes accuracy.json next to the input and prints a short report.
"""

import json
import sys
from collections import Counter
from pathlib import Path

ACTIONS = ["MoveAhead", "RotateLeft", "RotateRight", "Done"]


def parse_action(text):
    """Return the first valid action name in the model output, else None."""
    text = text.strip()
    for word in text.replace(",", " ").replace(".", " ").split():
        for action in ACTIONS:
            if word.lower() == action.lower():
                return action
    for action in ACTIONS:  # e.g. "MoveAhead<|im_end|>" glued to other tokens
        if action.lower() in text.lower():
            return action
    return None


def main(path):
    path = Path(path)
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    gold, pred = [], []
    for row in rows:
        gold.append(parse_action(row["label"]))
        pred.append(parse_action(row["predict"]))

    n = len(rows)
    correct = sum(g == p for g, p in zip(gold, pred))
    invalid = sum(p is None for p in pred)
    confusion = Counter((g, p if p else "INVALID") for g, p in zip(gold, pred))
    per_class = {}
    for a in ACTIONS:
        total = sum(1 for g in gold if g == a)
        hit = confusion[(a, a)]
        per_class[a] = {"n": total, "recall": round(hit / total, 4) if total else None}
    pred_dist = Counter(p if p else "INVALID" for p in pred)

    result = {
        "file": str(path),
        "samples": n,
        "accuracy": round(correct / n, 4) if n else None,
        "invalid_rate": round(invalid / n, 4) if n else None,
        "per_class_recall": per_class,
        "predicted_distribution": dict(pred_dist),
        "confusion": {f"{g}->{p}": c for (g, p), c in sorted(confusion.items(), key=str)},
    }
    (path.parent / "accuracy.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    print(f"samples {n}   accuracy {result['accuracy']:.2%}   invalid outputs {result['invalid_rate']:.2%}")
    for a in ACTIONS:
        r = per_class[a]["recall"]
        print(f"  {a:<12} n={per_class[a]['n']:<5} recall={'-' if r is None else f'{r:.2%}'}")
    print(f"  predicted: {dict(pred_dist)}")


if __name__ == "__main__":
    main(sys.argv[1])
