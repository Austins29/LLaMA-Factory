"""Identical first-step inputs, one changed factor per condition; CPU compatible."""
import argparse
import csv
import json
import time
from io import BytesIO
import sys
from pathlib import Path
from PIL import Image

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"task4_eval"))
from closed_loop_eval import ModelPolicy, parse_action, frame_diff
from frames import encode


def sample(split):
    with (ROOT/f"task5_experiments/baseline_analysis/results/final_{split}_indexed.csv").open() as f:
        starts={r["episode_id"]:r for r in csv.DictReader(f) if r["step"]=="0"}
    if split=="heldout":
        with (ROOT/"task5_experiments/baseline_analysis/results/final_starts.csv").open() as f:
            archived={r["episode_id"]:r for r in csv.DictReader(f)}
        # Six mismatches plus two deterministic controls. Do not treat as population estimates.
        ids=[k for k,r in archived.items() if r["same"]=="False"]
        ids+=sorted(k for k in archived if k not in ids)[:2]
        for k in starts:
            starts[k]["closed"]=archived[k]["closed"]
    else:
        ids=[]
        seen=set()
        for k in sorted(starts):
            scene=k.split("_")[0]
            if scene not in seen:
                ids.append(k)
                seen.add(scene)
    return starts,ids


def main():
    a=argparse.ArgumentParser()
    a.add_argument("--model",required=True)
    a.add_argument("--out",type=Path,required=True)
    a.add_argument("--split",choices=["heldout","val"],required=True)
    a.add_argument("--traces",type=Path)
    a.add_argument("--all",action="store_true")
    a.add_argument("--ids",nargs="+",help="explicit selection for a follow-up on specific episodes")
    a.add_argument("--conditions",nargs="+", choices=["jpeg","rgb","batch8","merged","fp32","recoded"],default=["jpeg","rgb","batch8","merged"])
    a.add_argument("--threads",type=int,default=4)
    a.add_argument("--stream-fp32",action="store_true",help="upcast frozen BF16 matrices at each use to reduce CPU memory")
    opt=a.parse_args()
    # Avoid retaining transient batch activations between CPU runs.
    if sys.platform.startswith("linux"):
        import ctypes
        libc=ctypes.CDLL(None)
        if hasattr(libc,"mallopt"):
            libc.mallopt(-1, 1024*1024)  # glibc M_TRIM_THRESHOLD
    import torch
    import peft
    import transformers
    from transformers import AutoModelForImageTextToText, AutoProcessor
    from peft import PeftModel
    if "fp32" in opt.conditions and len(opt.conditions)>1:
        a.error("Run fp32 separately to avoid holding two models in memory")
    if set(opt.conditions).intersection({"rgb","recoded"}) and not opt.traces:
        a.error("Pass a traces folder for RGB")
    opt.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(opt.threads)
    starts, selection=sample(opt.split)
    if opt.all:
        selection=list(starts)
    if opt.ids:
        if not set(opt.ids)<=set(starts) or len(set(opt.ids))!=len(opt.ids):
            a.error("Unknown or duplicate episode")
        selection=opt.ids
    fp32="fp32" in opt.conditions
    dtype=torch.float32 if fp32 and not opt.stream_fp32 else torch.bfloat16
    processor=AutoProcessor.from_pretrained(opt.model)
    processor.tokenizer.padding_side="left"
    model=AutoModelForImageTextToText.from_pretrained(opt.model,dtype=dtype)
    if fp32 and opt.stream_fp32:
        # Exactly widen the saved BF16 weights without a persistent 8 GB copy.
        # No rounding back into storage and no writes to checkpoint parameters.
        class Widen(torch.nn.Module):
            def forward(self,v):
                return v.float()
        for mod in list(model.modules()):
            for key,param in list(mod.named_parameters(recurse=False)):
                if param.is_floating_point() and param.dtype!=torch.float32:
                    if param.numel()>=1024*1024:
                        torch.nn.utils.parametrize.register_parametrization(mod,key,Widen(),unsafe=True)
                    else:
                        param.data=param.data.float()
    model=PeftModel.from_pretrained(model,ROOT/"task3_train/saves/final").eval()
    builder=ModelPolicy.__new__(ModelPolicy)
    builder.history=4
    env=dict(torch=torch.__version__,transformers=transformers.__version__,peft=peft.__version__,
             threads=opt.threads,stream_fp32=opt.stream_fp32,split=opt.split,selection=selection)
    for condition in sorted(opt.conditions,key=lambda k:k=="merged"):
        dest=opt.out/f"{opt.split}_{condition}.jsonl"
        meta=dest.with_suffix(".config.json")
        if meta.exists() and json.loads(meta.read_text())!=env:
            raise ValueError("Probe configuration changed. Use a fresh output folder.")
        meta.write_text(json.dumps(env,indent=2))
        done={json.loads(l)["episode_id"] for l in dest.read_text().splitlines()} if dest.exists() else set()
        if condition=="merged":
            model=model.merge_and_unload().eval()
        batch=8 if condition=="batch8" else 1
        for first in range(0,len(selection),batch):
            ids=selection[first:first+batch]
            if set(ids)<=done:
                continue
            images, texts, diffs=[],[],[]
            for k in ids:
                ep=json.loads((ROOT/f"data/episodes/{opt.split}/{k}.json").read_text())
                jpeg=Image.open(ROOT/"data"/starts[k]["image"]).convert("RGB")
                rgb=Image.open(opt.traces/k/"000.png").convert("RGB") if condition in ("rgb","recoded") else jpeg
                if condition=="recoded":
                    rgb=Image.open(BytesIO(encode(rgb))).convert("RGB")
                texts.append(builder.build_text(ep["instruction"],[]))
                images.append(rgb)
                diffs.append(frame_diff(jpeg,rgb))
            tic=time.monotonic()
            inputs=processor(text=texts,images=images,padding=True,return_tensors="pt")
            with torch.inference_mode():
                gen=model.generate(**inputs,do_sample=False,max_new_tokens=8)
            outputs=processor.batch_decode(gen[:,inputs["input_ids"].shape[1]:],skip_special_tokens=True)
            elapsed=time.monotonic()-tic
            with dest.open("a") as f:
                for k,raw,mae in zip(ids,outputs,diffs,strict=True):
                    if k in done:
                        continue
                    action,valid=parse_action(raw)
                    row=dict(episode_id=k,step=0,condition=condition,action=action,valid=valid,raw=raw,
                             label=starts[k]["label"],offline=starts[k]["prediction"],
                             closed=starts[k].get("closed"),jpeg_mae=mae,batch_size=len(ids),batch_seconds=round(elapsed,3))
                    f.write(json.dumps(row)+"\n")
            print(condition,ids,outputs,round(elapsed,2),flush=True)
            del inputs, gen
            if batch>1 and sys.platform.startswith("linux") and hasattr(libc,"malloc_trim"):
                libc.malloc_trim(0)


if __name__=="__main__":
    main()
