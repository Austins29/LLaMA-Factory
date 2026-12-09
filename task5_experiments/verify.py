"""Offline validation of the data, config pairs, reports and experiment tests."""
from pathlib import Path
import csv
import re
import subprocess
import sys
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def check(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    subprocess.run([sys.executable, str(HERE/"build_dataset.py"), "--check-only"], check=True)
    with (HERE/"dataset_improvement/results/variants.csv").open() as f:
        ids = [r["name"] for r in csv.DictReader(f)]
    check(len(set(ids)) == 8, "Missing experiments")
    configs = HERE / "training_configs"
    check(len(list(configs.glob("*.yaml"))) == 2*len(ids), "Unexpected config count")
    for name in ids:
        train, pred = [yaml.safe_load((configs/f"{name}_{mode}.yaml").read_text())
                       for mode in ("train", "predict")]
        check(train["dataset"] == "vln_"+name and train["do_train"], name)
        check(train["output_dir"] == pred["adapter_name_or_path"] == "outputs/"+name, name)
        check(pred["do_predict"] and pred["output_dir"] == f"outputs/{name}/predict_val", name)
        check(train["freeze_vision_tower"] and train["freeze_multi_modal_projector"], name)
        for d in (train, pred):
            check(d["dataset_dir"] == "dataset" and d["eval_dataset"] == "vln_val", name)
            check(d["image_max_pixels"] == 320**2 and d["finetuning_type"] == "lora", name)
    for doc in [ROOT/"README.md", HERE/"README.md", HERE/"RESULTS.md"]:
        for link in re.findall(r"\]\(([^)]+)\)", doc.read_text(encoding="utf-8")):
            if not link.startswith(("https://", "http://", "#")):
                check((doc.parent/link.split("#")[0]).exists(), f"{doc.name} links to {link}")
    print("Validated all eight training/prediction pairs and local documentation links.", flush=True)
    for part in ("baseline_analysis", "dataset_analysis", "dataset_improvement"):
        subprocess.run([sys.executable,"-m","unittest","discover","-s",str(HERE/part)],
                       cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
