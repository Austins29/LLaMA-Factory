"""E04. Preflight or run a fair, val-only checkpoint comparison in a new folder."""
import argparse
import csv
import json
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
TASK = ROOT/"task3_train"
sys.path.insert(0, str(TASK))
from index_predictions import expected, index
from accuracy import ACTIONS


def metrics(rows):
    recall = {}
    for action in ACTIONS:
        subset = [x for x in rows if x["label"] == action]
        recall[action] = sum(x["prediction"] == action for x in subset) / len(subset)
    return dict(n=len(rows), correct=sum(x["label"] == x["prediction"] for x in rows),
                macro_recall=statistics.mean(recall.values()), recall=recall)


def verify_data(path):
    for split in ("train", "val"):
        with (path/f"{split}.jsonl").open() as f:
            for ref, line in zip(expected(ROOT/"data",split,4), f, strict=True):
                eid, step, image, label, prompt = ref
                obj = json.loads(line)
                if obj["images"] != [image] or obj["messages"] != [
                    {"role":"user","content":prompt},{"role":"assistant","content":label}
                ] or not (path/image).is_file():
                    raise ValueError(f"Unexpected training data at {eid}/{step}")


def usable(path):
    weights = path/"adapter_model.safetensors"
    if not weights.is_file() or not (path/"adapter_config.json").is_file():
        return False
    from safetensors import safe_open
    with safe_open(weights, framework="pt") as f:
        return any("lora_A" in k for k in f.keys()) and any("lora_B" in k for k in f.keys())


def execute(command, log):
    start = time.monotonic()
    with log.open("x") as f:
        subprocess.run(command, cwd=TASK, stdout=f, stderr=subprocess.STDOUT, check=True)
    return time.monotonic()-start


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data",type=Path,default=ROOT/"vln_h4")
    p.add_argument("--one",type=Path,default=TASK/"saves/sw_lr2e-4")
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--run",action="store_true",help="train if needed and evaluate both runs")
    a = p.parse_args()
    out, data, one, final = a.output.resolve(), a.data.resolve(), a.one.resolve(), TASK/"saves/final"
    verify_data(data)
    import torch
    available = bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported())
    recipe = json.loads((TASK/"saves/sw_lr2e-4/run_info.json").read_text(encoding="utf-8-sig"))
    args = recipe["overrides"]
    found = usable(one)
    if not found:
        one = out/"retrained_epoch1"
    with (ROOT/"task5_experiments/baseline_analysis/results/final_val_indexed.csv").open() as f:
        baseline = metrics(list(csv.DictReader(f)))
    flags = dict(final_available=usable(final), original_epoch1_available=found,
                 cuda_bf16=available, llamafactory=bool(shutil.which("llamafactory-cli")),
                 full_h4_verified=True, overrides=args, archived_final_val=baseline)
    print(json.dumps(flags,indent=2))
    if not a.run:
        out.mkdir(parents=True,exist_ok=True)
        (out/"preflight.json").write_text(json.dumps(flags,indent=2)+"\n")
        return
    if not flags["final_available"] or not flags["llamafactory"] or not available:
        raise SystemExit("Missing adapter or BF16 training/prediction environment. See preflight.")
    if out.exists():
        raise FileExistsError("Use a new directory for each paired comparison")
    out.mkdir(parents=True)
    import yaml
    program = ["llamafactory-cli","train"]
    train = program+["configs/train_base.yaml",f"output_dir={one}",f"dataset_dir={data}",*args]
    record = dict(preflight=flags, source="original" if found else "retrained", command=train)
    (out/"protocol.json").write_text(json.dumps(record,indent=2))
    if not found:
        record["train_s"] = execute(train,out/"train.log")
        if not usable(one):
            raise RuntimeError("Training did not produce a LoRA adapter")
    for name, adapter in (("final",final),("epoch1",one)):
        params = yaml.safe_load((TASK/"configs/train_base.yaml").read_text())
        config = {k:params[k] for k in ("model_name_or_path","image_max_pixels","trust_remote_code",
            "stage","finetuning_type","template","cutoff_len","preprocessing_num_workers",
            "dataloader_num_workers","report_to","bf16")}
        pred = out/f"{name}_offline"
        config.update(do_predict=True, dataset_dir=str(data), eval_dataset="vln_val", output_dir=str(pred),
                    per_device_eval_batch_size=8, predict_with_generate=True, do_sample=False,
                    max_new_tokens=8, adapter_name_or_path=str(adapter))
        cfg = out/f"{name}.yaml"
        cfg.write_text(yaml.safe_dump(config))
        off_s = execute(program+[str(cfg)],out/f"{name}_offline.log")
        scores = metrics(index(ROOT/"data","val",pred/"generated_predictions.jsonl"))
        loop = out/f"{name}_closed"
        loop_s = execute([sys.executable,str(ROOT/"task5_experiments/evaluation/closed_loop.py"),"--split","val",
                        "--out",str(loop),"--policy","model","--adapter",str(adapter),"--no-video",
                        "--dtype","float32","--history","4","--image-side","448","--max-steps","50"],out/f"{name}_closed.log")
        rows = list(map(json.loads,(loop/"episodes.jsonl").read_text().splitlines()))
        ids = {x[0] for x in expected(ROOT/"data","val",4)}
        if len(rows) != len(ids) or {x["episode_id"] for x in rows} != ids:
            raise ValueError("Missing val episodes")
        record[name] = dict(offline=scores, offline_s=off_s, loop_s=loop_s,
              stopped=sum(r["stopped"] for r in rows), success=sum(r["success_1_5"] for r in rows),
              reached=sum(r["oracle_success_1_5"] for r in rows),
              closed=json.loads((loop/"summary.json").read_text()))
        (out/"comparison.json").write_text(json.dumps(record,indent=2)+"\n")


if __name__ == "__main__":
    main()
