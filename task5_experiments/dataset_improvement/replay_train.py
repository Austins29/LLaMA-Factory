"""Replay complete, unmodified candidate train episodes. One output per episode."""
from pathlib import Path
import argparse
import json
import sys
import math
import time
from collections import defaultdict
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"navgen"))
from simenv import SimEnv, find_object, planar_dist
import nav_graph as graph
import constants as C

INDEX=ROOT/"task5_experiments/dataset_analysis/candidate.jsonl"
F,L,R,D=C.ACTIONS


def episodes():
    eps={}
    for row in map(json.loads,INDEX.read_text().splitlines()):
        if row["split"]!="train":
            continue
        e=json.loads((ROOT/"data"/row["json"]).read_text())
        assert e["split"]==C.split_of(e["scene"])=="train" and e["teleports_used"]==0
        assert e["labels"][-1]==D and e["labels"].count(D)==1
        eps[e["episode_id"]]=e
    assert len(eps)==627 and sum(len(e["labels"]) for e in eps.values())==10984
    return eps


def scenes(eps, shards, shard):
    groups=defaultdict(list)
    for k,e in eps.items():
        groups[e["scene"]].append(k)
    loads=[0]*shards
    def size(s):
        return sum(eps[k]["num_frames"] for k in groups[s])
    selected=[]
    for scene in sorted(groups,key=lambda s:(-size(s),s)):
        ix=loads.index(min(loads))
        loads[ix]+=size(scene)
        if ix==shard:
            selected.append((scene,sorted(groups[scene])))
    return selected


def atomic(file,obj):
    file.parent.mkdir(parents=True,exist_ok=True)
    tmp=file.with_suffix(".partial")
    tmp.write_text(json.dumps(obj,separators=(",",":"))+"\n")
    tmp.replace(file)


def node(p):
    return round(p["x"],2),round(p["z"],2)


def mae(a,b):
    return round(float(np.abs(a.astype(np.int16)-b).mean()),5)


def png(frame,path):
    Image.fromarray(frame).resize((320,320),Image.Resampling.BICUBIC).save(path,compress_level=1)


def replay(env,ep,adj,out,save):
    k=ep["episode_id"]
    ev=env.teleport(ep["start_pose"])
    if not ev.metadata["lastActionSuccess"]:
        raise RuntimeError(f"start failed {k}")
    y=ep["labels"]
    rows=[]
    prev_img=prev_pose=None
    if save:
        (out/"frames"/k).mkdir(parents=True,exist_ok=True)
    for i,(action,ref) in enumerate(zip(y,ep["frames"],strict=True)):
        rgb,pose=env.capture(ev)
        goal=find_object(ev,ep["goal_object_id"])
        if goal is None:
            raise RuntimeError(f"missing goal {k}")
        with Image.open(ROOT/"data"/ref["file"]) as im:
            diff=mae(rgb,np.asarray(im.convert("RGB")))
        if save:
            png(rgb,out/"frames"/k/f"{i:03d}.png")
        yaw=int(round(pose["yaw"]))%360
        reachable=sorted(graph.yaw_between(node(pose),b) for b in adj.get(node(pose),[]))
        dist=planar_dist(pose,goal["position"])
        rec=dict(episode_id=k,step_id=i,agent_pose=pose,goal_position=goal["position"],
                 goal_distance=dist,goal_visible=bool(goal["visible"]),in_range=dist<=C.SUCCESS_DIST,
                 previous_action=y[i-1] if i else None,history=y[max(0,i-4):i],expert_action=action,
                 action_success=bool(ev.metadata["lastActionSuccess"]) if i else None,
                 error=ev.metadata.get("errorMessage","") if i else None,
                 actual_displacement=planar_dist(pose,prev_pose) if i else None,
                 image_change=mae(rgb,prev_img) if i else None,source_mae=diff,
                 position_error=planar_dist(pose,ref["pose"]),
                 yaw_error=abs((yaw-ref["pose"]["yaw"]+180)%360-180),
                 remaining_path_length=y[i:].count(F)*C.GRID_SIZE,
                 remaining_actions=len(y)-1-i,open_headings=reachable,forward_edge=yaw in reachable)
        rows.append(rec)
        prev_img,prev_pose=rgb.copy(),pose
        if action!=D:
            ev=env.step(action)
    atomic(out/"episodes"/f"{k}.json",rows)
    return rows


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--shards",type=int,default=1)
    p.add_argument("--shard",type=int,default=0)
    p.add_argument("--no-frames",action="store_true")
    args=p.parse_args()
    assert 0<=args.shard<args.shards
    eps=episodes()
    env=None
    start=time.monotonic()
    n=0
    try:
        for scene,keys in scenes(eps,args.shards,args.shard):
            todo=[k for k in keys if not (args.out/"episodes"/(k+".json")).exists()]
            if not todo:
                continue
            if env is None:
                env=SimEnv(scene)
            else:
                env.reset(scene)
            nodes,adj=env.graph()
            atomic(args.out/"graphs"/(scene+".json"),list(nodes))
            for k in todo:
                rows=replay(env,eps[k],adj,args.out,not args.no_frames)
                n+=len(rows)
                print(k,n,"failed",sum(r["action_success"] is False for r in rows),
                      "max_err",round(max(r["position_error"] for r in rows),3),
                      "done",rows[-1]["in_range"],rows[-1]["goal_visible"],
                      "seconds",round(time.monotonic()-start,1),flush=True)
    finally:
        if env:
            env.stop()


if __name__=="__main__":
    main()
