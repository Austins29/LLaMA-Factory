"""Verify real Qwen patch grids and compare training and inference transforms."""
import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from PIL import Image
from select_data import ROOT, HERE
from export_h4 import resize
sys.path.insert(0,str(ROOT/"task5_experiments/evaluation"))
from closed_loop import ModelPolicy


def main():
    import torch
    from transformers import AutoProcessor
    p=argparse.ArgumentParser()
    p.add_argument("--model",default="Qwen/Qwen3-VL-2B-Instruct")
    args=p.parse_args()
    torch.set_num_threads(2)
    processor=AutoProcessor.from_pretrained(args.model)
    report={}
    rows=[json.loads(x) for x in (HERE/"candidate.jsonl").read_text().splitlines()]
    for split in ("train","val","test","heldout"):
        ep=next(r for r in rows if r["split"]==split)
        k=ep["episode_id"]
        img=Image.open(ROOT/f"data/frames/{k}/000.jpg").convert("RGB")
        images=[]
        model=ModelPolicy.__new__(ModelPolicy)
        model.history=4
        model.torch=torch
        model.model=SimpleNamespace(generate=Mock(return_value=torch.ones((1,2),dtype=torch.long)))
        model.processor=Mock(side_effect=lambda **kw: images.extend(kw["images"]) or {"input_ids":torch.ones((1,1))})
        model.processor.batch_decode=Mock(return_value=["Done"])
        grids=[]
        for side in (None,320):
            model.image_side=side
            model.act(img,ep["instruction"],[])
            seen=images[-1]
            assert seen.tobytes()==(img if not side else resize(img)).tobytes()
            processed=processor(text=[model.build_text(ep["instruction"],[])],images=[seen],return_tensors="pt")
            grids.append(processed["image_grid_thw"][0].tolist())
        assert grids==[[1,28,28],[1,20,20]]
        report[split]=dict(episode=k,grids=grids,merged_tokens=[196,100])
    print(report)
    (HERE/"input_check.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    main()
