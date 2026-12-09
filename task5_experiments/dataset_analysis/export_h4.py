"""Portable H4 dataset. Downsample decoded observations once, store losslessly."""
import argparse
import csv
from io import BytesIO
import json
from pathlib import Path
import sys
from zipfile import ZipFile, ZIP_STORED, ZIP_DEFLATED
from PIL import Image
from select_data import ROOT, HERE, DATA
sys.path.insert(0,str(ROOT/"task2_vln"))
from navigation_prompt import user_prompt
from prepare_dataset import registry_entry
from summarize import summarize

SPLITS=("train","val","test","heldout")
SIDE=320


def resize(image):
    return image.convert("RGB").resize((SIDE,SIDE),Image.Resampling.BICUBIC)


def source_eps():
    return [json.loads((DATA/json.loads(line)["json"]).read_text())
            for line in (HERE/"candidate.jsonl").read_text().splitlines()]


def build(out):
    eps=source_eps()
    with ZipFile(out,"x") as z:
        def put(name, obj):
            z.writestr("vln15k_h4/"+name,obj,compress_type=ZIP_DEFLATED)
        put("dataset_info.json",json.dumps({f"vln_{s}":registry_entry(f"{s}.jsonl") for s in SPLITS},indent=2))
        put("selection.csv",(HERE/"selection.csv").read_bytes())
        stats=summarize(eps)
        stats.update(history_length=4,side=SIDE,source_side=448,resampling="PIL bicubic, lossless PNG")
        put("statistics.json",json.dumps(stats,indent=2))
        put("episode_manifest.jsonl","".join(json.dumps({k:v for k,v in e.items() if k not in ("labels","frames")})+"\n" for e in eps))
        for s in SPLITS:
            lines=[]
            for e in eps:
                if e["split"]!=s:
                    continue
                for i,(frame,label) in enumerate(zip(e["frames"],e["labels"],strict=True)):
                    name=frame["file"].replace(".jpg",".png")
                    with Image.open(DATA/frame["file"]) as im:
                        if im.size!=(448,448) or im.mode!="RGB":
                            raise ValueError(name)
                        buf=BytesIO()
                        resize(im).save(buf,format="PNG",compress_level=2)
                    z.writestr("vln15k_h4/"+name,buf.getvalue(),compress_type=ZIP_STORED)
                    row={"messages":[{"role":"user","content":user_prompt(e["instruction"],e["labels"][:i],4)},
                                     {"role":"assistant","content":label}],"images":[name]}
                    lines.append(json.dumps(row,separators=(",",":"))+"\n")
            put(s+".jsonl","".join(lines))
            print(s,len(lines),flush=True)


def verify(out):
    eps=source_eps()
    ids=set()
    scenes={}
    counts={}
    with ZipFile(out) as z:
        assert len(z.namelist())==len(set(z.namelist()))
        info=json.loads(z.read("vln15k_h4/dataset_info.json"))
        for s in SPLITS:
            assert info["vln_"+s]==registry_entry(s+".jsonl")
            rows=iter(z.read("vln15k_h4/"+s+".jsonl").decode().splitlines())
            counts[s]=0
            for e in eps:
                if e["split"]!=s:
                    continue
                assert scenes.setdefault(e["scene"],s)==s
                assert not e["teleports_used"] and e["labels"].count("Done")==1 and e["labels"][-1]=="Done"
                for i,label in enumerate(e["labels"]):
                    row=json.loads(next(rows))
                    key=f'frames/{e["episode_id"]}/{i:03d}'
                    assert row["images"]==[key+".png"] and key not in ids
                    ids.add(key)
                    prev=", ".join(e["labels"][max(0,i-4):i]) or "none"
                    prompt=(f"<image>\nGoal: {e['instruction']}\nRecent actions (oldest first): {prev}\n"
                            "Choose exactly one action: MoveAhead, RotateLeft, RotateRight, Done. Reply with the action only.")
                    assert row["messages"]==[{"role":"user","content":prompt},{"role":"assistant","content":label}]
                    with Image.open(BytesIO(z.read("vln15k_h4/"+key+".png"))) as img, Image.open(DATA/(key+".jpg")) as src:
                        assert img.mode=="RGB" and img.size==(320,320) and img.format=="PNG"
                        assert img.tobytes()==src.resize((320,320),Image.Resampling.BICUBIC).tobytes()
                    counts[s]+=1
            assert next(rows,None) is None
            print("verified",s,counts[s],flush=True)
        assert len(ids)==15000==sum(k.endswith(".png") for k in z.namelist()) and len(scenes)==118
        assert counts==dict(train=10984,val=1658,test=1117,heldout=1241)
    (HERE/"verified.json").write_text(json.dumps(dict(episodes=len(eps),samples=len(ids),scenes=len(scenes),
        splits=counts,history=4,dimensions=[320,320],image_checks=len(ids)),indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("--verify-only",action="store_true")
    a=p.parse_args()
    if not a.verify_only:
        build(a.out)
    verify(a.out)
