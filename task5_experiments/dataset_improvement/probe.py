"""A small in-sample old-adapter check. No fitting and no use for selection."""
import argparse
import json
import sys
import time
from pathlib import Path
from collections import defaultdict,Counter
from PIL import Image
from recovery_audit import stops,read,RESULT,csv_out
from replay_train import ROOT,F,L,R,D
from variants import original_frames,pose_key
sys.path.insert(0,str(ROOT/"task4_eval"))
from closed_loop_eval import ModelPolicy,parse_action


def sample(eps,traces,extra):
    cases=[]
    refs=original_frames(eps,traces)
    def add(group,k,r,sid=None):
        src,i=refs.get(pose_key(eps[k],r),(sid,r["step_id"])) if sid else (k,r["step_id"])
        cases.append(dict(group=group,parent=k,scene=eps[k]["scene"],room=eps[k]["room_type"],
            segment=sid or k,step=r["step_id"],src=src,image_step=i,history=r["history"],
            original_label=r["expert_action"],distance=r["goal_distance"],visible=r["goal_visible"]))
    for room in sorted({eps[k]["room_type"] for k in traces}):
        keys=[k for k in sorted(traces) if eps[k]["room_type"]==room]
        candidates=[k for k in keys if stops(traces[k])["B"]<stops(traces[k])["C"]<stops(traces[k])["A"]]
        if candidates:
            k=candidates[0]
            for key in "BCA":
                add(key,k,traces[k][stops(traces[k])[key]])
        controls=[(k,r) for k in keys for r in traces[k] if r["history"]==[F]*4 and r["expert_action"]==F and not r["in_range"]]
        if controls:
            add("straight",*controls[0])
        for kind in ["collision","deviation"]:
            gs=[g for t in extra for g in t["segments"] if not g.get("supplement") and g["parent"] in keys and g["kind"]==kind
                and not g["rows"][0]["in_range"] and g["rows"][0]["expert_action"] in (L,R)]
            if gs:
                g=sorted(gs,key=lambda g:(g["rows"][0]["history"]!=[F]*4,g["segment_id"]))[0]
                add(kind,g["parent"],g["rows"][0],g["segment_id"])
    return cases


def run(args):
    import torch
    from transformers import AutoModelForImageTextToText,AutoProcessor
    from peft import PeftModel
    # Allow the companion collector to reach each room type before sampling.
    deadline=time.monotonic()+360
    while not args.scenes_from and not list((args.aug/"scenes").glob("FloorPlan4??.json")):
        if time.monotonic()>deadline:
            break
        time.sleep(5)
    eps,traces,extra=read(args.source,args.aug,True)
    if args.scenes_from:
        available=set(json.loads(args.scenes_from.read_text())["available_scenes"])
        extra=[t for t in extra if t["scene"] in available]
        assert len(extra)==len(available)
    cases=sample(eps,traces,extra)
    assert len(traces)==627
    assert len(cases)>0
    args.out.mkdir(exist_ok=True,parents=True)
    dest=args.out/"old_model_probe.jsonl"
    if dest.exists():
        raise ValueError("choose a new probe directory")
    torch.set_num_threads(args.threads)
    proc=AutoProcessor.from_pretrained(args.model)
    model=AutoModelForImageTextToText.from_pretrained(args.model,dtype=torch.bfloat16)
    model=PeftModel.from_pretrained(model,ROOT/"task3_train/saves/final").eval()
    builder=ModelPolicy.__new__(ModelPolicy)
    builder.history=4
    print("probe",len(cases),len(extra),flush=True)
    for item in cases:
        src,i=item["src"],item["image_step"]
        if src.startswith("aug_"):
            img=Image.open(args.aug/"frames"/src/f"{i:03d}.png").convert("RGB")
        else:
            img=Image.open(ROOT/"data"/eps[src]["frames"][i]["file"]).convert("RGB").resize((320,320),Image.Resampling.BICUBIC)
        text=builder.build_text(eps[item["parent"]]["instruction"],item["history"])
        inputs=proc(text=[text],images=[img],return_tensors="pt")
        assert inputs["image_grid_thw"][0].tolist()==[1,20,20]
        start=time.monotonic()
        with torch.inference_mode():
            gen=model.generate(**inputs,do_sample=False,max_new_tokens=8)
        raw=proc.batch_decode(gen[:,inputs["input_ids"].shape[1]:],skip_special_tokens=True)[0]
        act,valid=parse_action(raw)
        row=dict(item,raw=raw,action=act,valid=valid,seconds=round(time.monotonic()-start,3))
        with dest.open("a") as f:
            f.write(json.dumps(row)+"\n")
        print(item["group"],item["parent"],act,row["seconds"],flush=True)
    (args.out/"probe_sources.json").write_text(json.dumps(dict(train_only=True,side=320,history=4,
        adapter="task3_train/saves/final",dtype="bfloat16",threads=args.threads,available_scenes=[t["scene"] for t in extra]),indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("source",type=Path)
    p.add_argument("aug",type=Path)
    p.add_argument("--model",required=True)
    p.add_argument("--scenes-from",type=Path)
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--out",type=Path,default=RESULT)
    run(p.parse_args())
