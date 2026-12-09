"""D01-D09. Input alignment, stopping counterfactuals and intervention audit."""
import argparse
import csv
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path
import statistics as st
from replay_train import episodes, F, L, R, D, C, planar_dist, ROOT
from collect import same

HERE=Path(__file__).resolve().parent
RESULT=HERE/"results"
NAMES={F:"F",L:"L",R:"R",D:"D"}


def csv_out(path,rows):
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def compressed(path,rows):
    with gzip.GzipFile(str(path),mode="wb",mtime=0) as f:
        for r in rows:
            f.write((json.dumps(r,separators=(",",":"))+"\n").encode())


def stops(rs):
    b=next(i for i,r in enumerate(rs) if r["in_range"])
    c=next(i for i,r in enumerate(rs) if r["in_range"] and r["goal_visible"])
    assert b<=c<len(rs)
    return {"A":len(rs)-1,"B":b,"C":c}


def label_rows(rs,policy):
    end=stops(rs)[policy]
    return [dict(r,expert_action=D if i==end else r["expert_action"])
            for i,r in enumerate(rs[:end+1])]


def read(source,aug=None,partial=False):
    eps=episodes()
    traces={}
    for k,e in sorted(eps.items()):
        f=source/"episodes"/(k+".json")
        if partial and not f.exists():
            continue
        rs=json.loads(f.read_text())
        assert len(rs)==len(e["labels"]) and rs[-1]["in_range"] and rs[-1]["goal_visible"], k
        for i,r in enumerate(rs):
            assert r["episode_id"]==k and i==r["step_id"]
            assert r["expert_action"]==e["labels"][i] and r["history"]==e["labels"][max(0,i-4):i]
            assert r["position_error"]<.005 and r["yaw_error"]<.1 and r["action_success"] is not False,k
            assert r["in_range"]==(r["goal_distance"]<=C.SUCCESS_DIST)
            if r["previous_action"]==F:
                assert abs(r["actual_displacement"]-C.GRID_SIZE)<.005
        traces[k]=rs
    extra=[]
    if aug:
        additions=defaultdict(lambda:dict(segments=[],rejections=[]))
        for file in sorted((aug/"left").glob("*.json")):
            supplement=json.loads(file.read_text())
            for key in ("segments","rejections"):
                for entry in supplement[key]:
                    additions[eps[entry["parent"]]["scene"]][key].append(entry)
        for s in sorted({eps[k]["scene"] for k in traces}):
            f=aug/"scenes"/(s+".json")
            if partial and not f.exists():
                continue
            t=json.loads(f.read_text())
            for key,entries in additions[s].items():
                t[key].extend(entries)
            assert s==t["scene"] and C.split_of(s)=="train"
            for g in t["segments"]:
                k=g["parent"]
                assert eps[k]["scene"]==s
                hist=eps[k]["labels"][:g["branch_step"]]
                collision=g["kind"]=="collision"
                for x in g["injected"]:
                    assert x["success"]!=collision
                    if collision:
                        assert x["action"]==F and x["displacement"]<.005
                    hist.append(x["action"])
                assert same(g["injected"][-1]["pose"],g["rows"][0]["agent_pose"])
                for i,r in enumerate(g["rows"]):
                    assert r["history"]==hist[-4:] and r["step_id"]==i
                    assert (r["expert_action"]==D)==(i==len(g["rows"])-1)
                    assert r["action_success"]==(i>0 or not collision)
                    hist.append(r["expert_action"])
                last=g["rows"][-1]
                assert same(last["agent_pose"],traces[k][-1]["agent_pose"])
                assert last["in_range"] and last["goal_visible"]
                assert not collision or g["rows"][0]["expert_action"]!=F
            extra.append(t)
    return eps,traces,extra


def annotation(rs,i):
    r=rs[i]
    y=r["expert_action"]
    nxt=rs[i+1]["expert_action"] if i+1<len(rs) else None
    return dict(after_four_forward=r["history"]==[F]*4,
                after_block=r["previous_action"]==F and r["actual_displacement"]<.005,
                first_turn=i==0 and y in (L,R),turn_after_forward=r["previous_action"]==F and y in (L,R),
                turn_before_stop=y in (L,R) and nxt==D,
                double_turn_start=y in (L,R) and nxt==y,
                boundary=1.5<r["goal_distance"]<=2,near_invisible=r["in_range"] and not r["goal_visible"])


def describe(eps,traces,extra,out):
    out.mkdir(exist_ok=True,parents=True)
    steps=[]
    per=[]
    counts=[]
    for k,rs in traces.items():
        e=eps[k]
        a,b,c=stops(rs).values()
        static=next(i for i,f in enumerate(e["frames"]) if planar_dist(f["pose"],e["goal_position"])<=C.SUCCESS_DIST)
        per.append(dict(episode=k,scene=e["scene"],room=e["room_type"],goal=e["goal_object_type"],
            template=e["template_id"],moves=e["num_move_actions"],A=a,B=b,C=c,
            extra_B=a-b,extra_C=a-c,visible_wait=c-b,static_B=static,
            B_action=NAMES[rs[b]["expert_action"]],C_action=NAMES[rs[c]["expert_action"]],
            left_range=int(any(not r["in_range"] for r in rs[b:])),
            near=sum(r["in_range"] for r in rs),visible_near=sum(r["in_range"] and r["goal_visible"] for r in rs),
            max_position_error=max(r["position_error"] for r in rs),max_mae=max(r["source_mae"] for r in rs)))
        for i,r in enumerate(rs):
            steps.append(dict(r,**annotation(rs,i),first_range=i==b,first_range_visible=i==c))
    csv_out(out/"episodes.csv",per)
    compressed(out/"decisions.jsonl.gz",steps)
    for policy in "ABC":
        flat=[r for rs in traces.values() for r in label_rows(rs,policy)]
        compressed(out/f"{policy}.jsonl.gz",({k:r[k] for k in ["episode_id","step_id","history","expert_action"]} for r in flat))
        counts.append(dict(policy=policy,train=len(flat),with_eval=len(flat)+4016,
            **{v:sum(r["expert_action"]==a for r in flat) for a,v in NAMES.items()},
            stop_invisible=sum(r["expert_action"]==D and not r["goal_visible"] for r in flat),
            near_continues=sum(r["in_range"] and r["expert_action"]!=D for r in flat),
            visible_near_continues=sum(r["in_range"] and r["goal_visible"] and r["expert_action"]!=D for r in flat),
            changed_endpoints=sum(e[policy]!=e["A"] for e in per),
            median_saved=st.median(e["A"]-e[policy] for e in per),
            avg_stop_distance=round(st.mean(rs[stops(rs)[policy]]["goal_distance"] for rs in traces.values()),4)))
    csv_out(out/"labels.csv",counts)
    groups=[]
    for key in ("room","goal","scene","template","moves"):
        for v in sorted({r[key] for r in per}):
            rows=[r for r in per if r[key]==v]
            groups.append(dict(group=key,value=v,episodes=len(rows),**{q:sum(r[q]+1 for r in rows) for q in "ABC"},
                 B_invisible=sum(r["B"]<r["C"] for r in rows),C_earlier=sum(r["C"]<r["A"] for r in rows),
                 left_range=sum(r["left_range"] for r in rows)))
    csv_out(out/"groups.csv",groups)
    probes=[p for t in extra for p in t["probes"]]
    for p in probes:
        p.setdefault("walked_prefix",False)
        p["target_1pct"]=int(p["goal_pixels"]>=p["pixels"]*.01)
        p["other_larger"]=int(p["other_pixels"]>=p["pixels"]*.01 and p["other_pixels"]>p["goal_pixels"])
        assert abs(p["distance"]-traces[p["episode_id"]][p["step_id"]]["goal_distance"])<1e-6
    if probes:
        csv_out(out/"probes.csv",probes)
    seg=[g for t in extra for g in t["segments"]]
    compressed(out/"branches.jsonl.gz",extra)
    if seg:
        csv_out(out/"interventions.csv",[dict(id=g["segment_id"],parent=g["parent"],scene=eps[g["parent"]]["scene"],
            branch=g["branch_step"],kind=g["kind"],style=g["style"],injected="".join(NAMES[x["action"]] for x in g["injected"]),
            first=NAMES[g["rows"][0]["expert_action"]],length=len(g["rows"]),distance=g["rows"][-1]["goal_distance"],
            initial_range=g["rows"][0]["in_range"],error=g["injected"][-1]["error"]) for g in seg])
    long=[r for r in steps if r["after_four_forward"]]
    summary=dict(episodes=len(per),steps=len(steps),scenes=len({e["scene"] for e in per}),
       movement_failures=sum(r["action_success"] is False for r in steps),
       after_block=sum(r["after_block"] for r in steps),max_position_error=max(r["position_error"] for r in steps),
       max_yaw_error=max(r["yaw_error"] for r in steps),mean_mae=st.mean(r["source_mae"] for r in steps),
       max_mae=max(r["source_mae"] for r in steps),mae_over_10=sum(r["source_mae"]>10 for r in steps),
       first_range=Counter(e["B_action"] for e in per),first_visible_range=Counter(e["C_action"] for e in per),
       changes_vs_static=sum(e["B"]!=e["static_B"] for e in per),left_range=sum(e["left_range"] for e in per),
       near=sum(e["near"] for e in per),near_visible=sum(e["visible_near"] for e in per),
       near_invisible=sum(r["near_invisible"] for r in steps),boundary=sum(r["boundary"] for r in steps),
       FFFF=Counter(NAMES[r["expert_action"]] for r in long),
       blocked_turn_candidates=sum(not r["forward_edge"] and r["expert_action"] in (L,R) for r in steps),
       branches=len(seg),intervention_scenes=len(extra),styles=Counter(g["style"] for g in seg),
       injected_failures=sum(not x["success"] for g in seg for x in g["injected"]),
       initial_pose_rejections=sum(len(t.get("initial_rejections",[])) for t in extra),
       prefix_branches=sum(g.get("walked_prefix",False) for g in seg),
       prefix_probes=sum(x["walked_prefix"] for x in probes),
       rejected=Counter(x["reason"] for t in extra for x in t["rejections"]),
       by_kind={kind:dict(episodes=len(gs),steps=sum(len(g["rows"]) for g in gs),
                   scenes=len({eps[g["parent"]]["scene"] for g in gs}),
                   first=Counter(NAMES[g["rows"][0]["expert_action"]] for g in gs),
                   repeats=Counter(len(g["injected"]) for g in gs)) for kind in ["collision","deviation"]
                   for gs in [[g for g in seg if g["kind"]==kind]]},
       probes={key:dict(n=len(ps),has_pixels=sum(p["goal_pixels"]>0 for p in ps),
                 substantial=sum(p["target_1pct"] for p in ps),distractor=sum(p["other_larger"] for p in ps))
               for key in ("boundary","far","terminal") for ps in [[p for p in probes if p["bucket"]==key]]})
    (out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(len(steps),len(seg),counts)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("source",type=Path)
    p.add_argument("aug",type=Path)
    p.add_argument("--out",type=Path,default=RESULT)
    p.add_argument("--partial",action="store_true")
    a=p.parse_args()
    if a.partial and a.out==RESULT:
        p.error("set --out to a separate directory for incomplete checks")
    describe(*read(a.source,a.aug,a.partial),a.out)
