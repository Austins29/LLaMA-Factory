"""Supplement underrepresented left-turn recoveries on verified training poses."""
import argparse
from collections import defaultdict
from pathlib import Path
import json
from replay_train import episodes,SimEnv,atomic,L,F
from collect import Reject,branch


def targets(eps,source):
    groups=defaultdict(lambda:defaultdict(list))
    for k,e in sorted(eps.items()):
        rs=json.loads((source/"episodes"/(k+".json")).read_text())
        for r in rs:
            if (not r["forward_edge"] and r["expert_action"]==L and r["history"]!=[F]*4
                and 2<=r["remaining_actions"]<=18):
                groups[e["room_type"]][e["scene"]].append((k,r["step_id"],rs))
    return groups


def main():
    p=argparse.ArgumentParser()
    p.add_argument("source",type=Path)
    p.add_argument("aug",type=Path)
    a=p.parse_args()
    eps=episodes()
    groups=targets(eps,a.source)
    env=None
    try:
        for room in ("kitchen","living_room","bedroom","bathroom"):
            path=a.aug/"left"/(room+".json")
            if path.exists():
                continue
            selected=[]
            rejected=[]
            by=groups[room]
            for scene in sorted(by,key=lambda s:(-len(by[s]),s)):
                base=a.aug/"scenes"/(scene+".json")
                if not base.exists():
                    raise RuntimeError("finish main collection in "+scene+" and resume")
                occupied={(g["parent"],g["branch_step"]) for g in json.loads(base.read_text())["segments"]}
                choices=[v for v in by[scene] if v[:2] not in occupied]
                if not choices:
                    continue
                if env is None:
                    env=SimEnv(scene)
                else:
                    env.reset(scene)
                for k,i,rs in sorted(choices,key=lambda v:(abs(v[2][v[1]]["remaining_actions"]-7),v[0],v[1])):
                    sid=f"aug_left_{k}_{i}"
                    seed=498+int(scene[9:])*10+i
                    try:
                        g=branch(env,eps[k],rs,i,"collision","near" if rs[i]["in_range"] else "missed_turn",
                                 seed,a.aug/"frames"/sid,sid)
                        if g["rows"][0]["expert_action"]!=L:
                            raise Reject("alternative first action")
                        g["supplement"]="left"
                        selected.append(g)
                    except Reject as ex:
                        rejected.append(dict(parent=k,step=i,reason=str(ex)))
                    if len(selected)>=6:
                        break
                if len(selected)>=6:
                    break
            atomic(path,dict(segments=selected,rejections=rejected))
            print(room,len(selected),len(rejected),flush=True)
    finally:
        if env:
            env.stop()


if __name__=="__main__":
    main()
