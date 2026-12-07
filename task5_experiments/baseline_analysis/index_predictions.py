"""Attach episode IDs and zero-based step IDs after validating prediction order.

Used only on complete, unshuffled single-split exports. The original predictions
do not carry image IDs, so retain this provenance in classification reports.
"""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"task2_vln"))
from navigation_prompt import user_prompt
sys.path.insert(0,str(ROOT/"task3_train"))
from accuracy import parse_action


def expected(data, split, history=4):
    for line in (data/"episodes.jsonl").read_text().splitlines():
        row=json.loads(line)
        if row["split"] != split:
            continue
        ep=json.loads((data/row["json"]).read_text())
        for k,label in enumerate(ep["labels"]):
            yield ep["episode_id"],k,ep["frames"][k]["file"],label,user_prompt(ep["instruction"],ep["labels"][:k],history)


def index(data, split, predictions, history=4):
    rows=[]
    with predictions.open(encoding="utf-8-sig") as f:
        for ref, line in zip(expected(data,split,history),f,strict=True):
            eid, step, image, label, prompt=ref
            row=json.loads(line)
            body=re.sub(r"<\|vision_start\|>(?:<\|image_pad\|>)+<\|vision_end\|>","<image>",row["prompt"])
            target="<|im_start|>user\n"+prompt+"<|im_end|>\n<|im_start|>assistant\n"
            if row["label"].strip()!=label or body!=target:
                raise ValueError(f"Unexpected prompt or label at {eid}/{step}")
            rows.append(dict(episode_id=eid,step=step,image=image,label=label,
                             prediction=parse_action(row["predict"]) or "INVALID",raw=row["predict"]))
    if not rows:
        raise ValueError("No rows")
    return rows


def write(path,rows):
    with path.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,default=ROOT/"data")
    p.add_argument("--out",type=Path,default=ROOT/"task5_experiments/baseline_analysis/results")
    p.add_argument("--run",default="final")
    p.add_argument("--split",choices=["val","heldout","test"],required=True)
    p.add_argument("--history",type=int,default=4)
    p.add_argument("--compare-archive",action="store_true")
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    pred=ROOT/f"task3_train/saves/{a.run}/predict_{a.split}/generated_predictions.jsonl"
    rows=index(a.data,a.split,pred,a.history)
    write(a.out/f"{a.run}_{a.split}_indexed.csv",rows)
    print(a.run,a.split,len(rows),"matched",sum(x["label"]==x["prediction"] for x in rows),"correct")
    if a.compare_archive and a.split=="heldout" and a.run in ("final","base_model"):
        policy="finetuned" if a.run=="final" else a.run
        with (ROOT/f"task4_eval/runs/{policy}/episodes.csv").open() as f:
            closed={x["episode_id"]:x for x in csv.DictReader(f)}
        starts=[x for x in rows if x["step"]==0]
        if set(closed)!={x["episode_id"] for x in starts}:
            raise ValueError("Different episode sets")
        for x in starts:
            y=closed[x["episode_id"]]
            x.update(closed=y["actions"].split()[0],start_frame_diff=y["start_frame_diff"])
            x["same"]=x["prediction"]==x["closed"]
        write(a.out/f"{a.run}_starts.csv",starts)
        print("First step differences:",[x["episode_id"] for x in starts if not x["same"]])


if __name__=="__main__":
    main()
