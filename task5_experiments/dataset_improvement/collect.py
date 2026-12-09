"""Branch from verified train poses. Only the replanned suffix is supervised."""
import argparse
import json
import random
import time
from pathlib import Path
from collections import defaultdict
import numpy as np
from replay_train import (episodes, SimEnv, C, F, L, R, D, atomic, node, graph,
                          find_object, planar_dist, png, mae)
from simenv import pose_of


class Reject(Exception):
    pass


def check(ok, reason):
    if not ok:
        raise Reject(reason)


def yaw(p):
    return round(p["yaw"]) % 360


def same(a,b):
    return planar_dist(a,b)<0.005 and yaw(a)==yaw(b) and abs(a["horizon"]-b["horizon"])<0.1


def proposals(traces,seed):
    rng=random.Random(seed)
    options=[]
    for k,rs in sorted(traces.items()):
        for i,r in enumerate(rs):
            expert=r["expert_action"]
            a=yaw(r["agent_pose"])
            turn=expert in (L,R)
            near=r["in_range"]
            if not r["forward_edge"] and (turn or expert==D):
                options.append((k,i,"collision","near" if near else "missed_turn"))
            if near or r["remaining_actions"]<3:
                continue
            if turn and rs[i+1]["expert_action"]==F:
                if r["forward_edge"]:
                    options.append((k,i,"deviation","skip_L" if expert==L else "skip_R"))
                if not i or rs[i-1]["expert_action"]!=expert:
                    options.append((k,i,"deviation","wrong_L" if expert==L else "wrong_R"))
            if expert==F:
                options.append((k,i,"deviation","early"))
                if any((a+b)%360 in r["open_headings"] for b in (90,-90)):
                    options.append((k,i,"deviation","detour"))
    rng.shuffle(options)
    return options


def perturb(r,style,seed):
    rng=random.Random(seed)
    if style in ("near","missed_turn"):
        return [F]*(1,2,4)[seed%3]
    if style.startswith("skip"):
        return [F]
    if style.startswith("wrong"):
        return [R if r["expert_action"]==L else L]
    if style=="early":
        return [rng.choice([L,R])]
    a=yaw(r["agent_pose"])
    acts=[b for b,d in [(L,-90),(R,90)] if (a+d)%360 in r["open_headings"]]
    return [rng.choice(acts),F]+([rng.choice([L,R])] if seed%2 else [])


def walk_prefix(env,ep,i):
    ev=env.teleport(ep["start_pose"])
    check(ev.metadata["lastActionSuccess"] and same(pose_of(ev),ep["start_pose"]),"invalid prefix start")
    for a in ep["labels"][:i]:
        ev=env.step(a)
        check(ev.metadata["lastActionSuccess"],"prefix failed")
    return ev


def branch(env,ep,rs,i,kind,style,seed,folder,seg_id):
    nodes,adj=env.graph()
    # The prefix has already been executed by replay_train. Restore its exact branch state once.
    start=rs[i]["agent_pose"]
    ev=env.teleport(start)
    walked=not (ev.metadata["lastActionSuccess"] and same(start,pose_of(ev)))
    if walked:
        ev=walk_prefix(env,ep,i)
    check(ev.metadata["lastActionSuccess"] and same(start,pose_of(ev)),"branch pose")
    rgb,prev=env.capture(ev)
    hist=ep["labels"][:i]
    injected=[]
    for a in perturb(rs[i],style,seed):
        ev=env.step(a)
        rgb2,p=env.capture(ev)
        success=bool(ev.metadata["lastActionSuccess"])
        moved=planar_dist(p,prev)
        if kind=="collision":
            check(not success and same(prev,p),"no confirmed collision")
        else:
            check(success and (moved>0.24 if a==F else yaw(prev)!=yaw(p)),"invalid perturbation")
        injected.append(dict(action=a,success=success,pose=p,displacement=moved,
                             image_change=mae(rgb,rgb2),error=ev.metadata.get("errorMessage","")))
        prev,rgb=p,rgb2
        hist.append(a)
    dst=rs[-1]["agent_pose"]
    path=graph.bfs(nodes,adj,node(prev),node(dst))
    check(bool(path),"no path")
    rng=random.Random(seed)
    plan=graph.plan_actions(path,yaw(prev),rng)
    end_yaw=graph.yaw_between(*path[-2:]) if len(path)>1 else yaw(prev)
    plan+=graph.turn_actions(end_yaw,yaw(dst),rng)+[D]
    check(kind!="collision" or plan[0]!=F,"repeat blocked edge")
    check(len(plan)<=60,"excess length")
    rows=[]
    for j,a in enumerate(plan):
        rgb,pose=env.capture(ev)
        obj=find_object(ev,ep["goal_object_id"])
        check(obj is not None,"missing target")
        d=planar_dist(pose,obj["position"])
        rows.append(dict(step_id=j,history=hist[-4:],expert_action=a,agent_pose=pose,
                         goal_distance=d,in_range=d<=C.SUCCESS_DIST,goal_visible=bool(obj["visible"]),
                         action_success=bool(ev.metadata["lastActionSuccess"])))
        if a==D:
            check(same(pose,dst) and d<=C.SUCCESS_DIST and obj["visible"],"bad endpoint")
        else:
            ev=env.step(a)
            check(ev.metadata["lastActionSuccess"],"failed correction")
            p=pose_of(ev)
            if a==F:
                check(abs(planar_dist(p,pose)-C.GRID_SIZE)<0.005,"wrong displacement")
            else:
                check(yaw(p)==(yaw(pose)+(90 if a==R else -90))%360,"wrong turn")
            hist.append(a)
        folder.mkdir(parents=True,exist_ok=True)
        png(rgb,folder/f"{j:03d}.png")
    return dict(segment_id=seg_id,parent=ep["episode_id"],branch_step=i,kind=kind,style=style,
                injected=injected,rows=rows,walked_prefix=walked)


def probe(env,ep,r,group):
    p=r["agent_pose"]
    ev=env.step("Teleport",position={k:p[k] for k in ("x","y","z")},
                rotation={"x":0,"y":p["yaw"],"z":0},horizon=p["horizon"],
                renderInstanceSegmentation=True)
    walked=not (ev.metadata["lastActionSuccess"] and same(pose_of(ev),p))
    if walked:
        walk_prefix(env,ep,r["step_id"])
        ev=env.step("Pass",renderInstanceSegmentation=True)
    check(ev.metadata["lastActionSuccess"] and same(pose_of(ev),p),"probe pose")
    check(ev.instance_segmentation_frame is not None and len(ev.instance_masks)>0,"missing masks")
    oid=ep["goal_object_id"]
    counts={k:int(np.count_nonzero(v)) for k,v in ev.instance_masks.items()
            if k==oid or k.split("|")[0] in C.GOAL_WHITELIST}
    other=max(((n,k) for k,n in counts.items() if k.split("|")[0]!=ep["goal_object_type"]),default=(0,""))
    return dict(episode_id=ep["episode_id"],step_id=r["step_id"],bucket=group,
                goal_pixels=counts.get(oid,0),pixels=int(np.prod(ev.frame.shape[:2])),
                other_pixels=other[0],other_id=other[1],distance=r["goal_distance"],
                visible=r["goal_visible"],expert=r["expert_action"],walked_prefix=walked)


def collect_scene(env,scene,eps,traces,out):
    seed=498+int(scene[9:])
    items=proposals(traces,seed)
    segments,probes,rejections=[],[],[]
    used=set()
    styles=["skip_L","skip_R","wrong_L","wrong_R","early","detour"]
    for ix in range(4):
        kind="collision" if ix<2 else "deviation"
        prefer=(("near" if ix==1 and seed%3==0 else "missed_turn") if ix<2
                else styles[(seed*2+ix-2)%6])
        def rank(item):
            k,i,_,s=item
            r=traces[k][i]
            return (k in used,s!=prefer,abs(r["remaining_actions"]-(7 if kind=="collision" else 5)))
        options=sorted([u for u in items if u[2]==kind],key=rank)
        if not options:
            continue
        for trial,(k,i,_,s) in enumerate(options[:7]):
            items.remove((k,i,kind,s))
            sid=f"aug_{scene[9:]}_{ix}"
            try:
                segment=branch(env,eps[k],traces[k],i,kind,s,seed*7+ix,out/"frames"/sid,sid)
            except Reject as e:
                rejections.append(dict(id=sid,parent=k,step=i,reason=str(e)))
                continue
            used.add(k)
            segments.append(segment)
            break
    for group in ["boundary","far","terminal"]:
        candidates=[]
        for k,rs in sorted(traces.items()):
            for r in rs:
                d=r["goal_distance"]
                if (group=="terminal" and r["expert_action"]==D or
                    group=="boundary" and C.SUCCESS_DIST<d<=2 or group=="far" and d>2):
                    candidates.append((k,r))
        rng=random.Random(seed)
        rng.shuffle(candidates)
        # Sample along approach directions, with one independent endpoint check per scene.
        if group!="terminal":
            candidates.sort(key=lambda kr:(kr[1]["expert_action"]!=F,kr[1]["goal_distance"]))
        for k,r in candidates[:1 if group=="terminal" else 3]:
            try:
                probes.append(probe(env,eps[k],r,group))
            except Reject as e:
                rejections.append(dict(parent=k,step=r["step_id"],reason=str(e)))
    atomic(out/"scenes"/(scene+".json"),dict(scene=scene,segments=segments,probes=probes,rejections=rejections))
    print(scene,len(segments),sum(len(s["rows"]) for s in segments),len(probes),len(rejections),flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--shards",type=int,default=1)
    p.add_argument("--shard",type=int,default=0)
    p.add_argument("--scenes",nargs="+",help="optional selection of training layouts")
    p.add_argument("--wait",type=int,default=0,help="maximum idle seconds waiting for replay")
    args=p.parse_args()
    assert 0<=args.shard<args.shards
    eps=episodes()
    groups=defaultdict(list)
    for k,e in eps.items():
        groups[e["scene"]].append(k)
    queue=[s for i,s in enumerate(sorted(groups)) if i%args.shards==args.shard and (not args.scenes or s in args.scenes)
           and not (args.out/"scenes"/(s+".json")).exists()]
    def file(k):
        return args.source/"episodes"/(k+".json")
    env=None
    idle=time.monotonic()
    try:
        while queue:
            s=next((s for s in queue if all(file(k).is_file() for k in groups[s])),None)
            if s is None:
                if time.monotonic()-idle>args.wait:
                    raise RuntimeError(f"pending replay for {queue}")
                time.sleep(5)
                continue
            traces={k:json.loads(file(k).read_text()) for k in groups[s]}
            valid={k:rs for k,rs in traces.items() if rs[-1]["in_range"] and rs[-1]["goal_visible"]
                   and all(r["action_success"] is not False and r["position_error"]<.005
                           and r["yaw_error"]<.1 for r in rs)}
            if env is None:
                env=SimEnv(s)
            else:
                env.reset(s)
            collect_scene(env,s,eps,valid,args.out)
            queue.remove(s)
            idle=time.monotonic()
    finally:
        if env:
            env.stop()


if __name__=="__main__":
    main()
