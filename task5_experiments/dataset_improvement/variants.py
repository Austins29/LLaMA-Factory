"""Fixed-budget paired experiments. No evaluation episodes are used for selection."""
from collections import Counter,defaultdict
import json
import random
from pathlib import Path
from recovery_audit import stops, label_rows, compressed, csv_out, NAMES
from replay_train import F,L,R,D,ROOT
from collect import yaw


def pose_key(e,r):
    p=r["agent_pose"]
    return (e["scene"],round(p["x"],3),round(p["y"],2),round(p["z"],3),yaw(p),round(p["horizon"],1))


def state_key(e,r):
    return (pose_key(e,r),e["instruction"],tuple(r["history"]))


def original_frames(eps,traces):
    refs={}
    for k,rs in sorted(traces.items()):
        for r in rs:
            refs.setdefault(pose_key(eps[k],r),(k,r["step_id"]))
    return refs


def record(k,r,src,i,kind,ident):
    return dict(parent=k,source=src,index=i,kind=kind,segment=ident,step=r["step_id"],
                history=r["history"],label=r["expert_action"])


def corrections(eps,traces,extra,cap):
    # Exactly repeated states, including their instruction and H4, add no new supervision.
    # Keep only the initial novel correction window. Once the clean trajectory is
    # rejoined (or a previously used state is reached), do not count the tail again.
    refs=original_frames(eps,traces)
    seen={state_key(eps[k],r) for k,rs in traces.items() for r in rs}
    segments=[g for t in extra for g in t["segments"]]
    random.Random(498).shuffle(segments)
    used=defaultdict(list)
    detail=[]
    for g in segments:
        k=g["parent"]
        e=eps[k]
        kind=g["kind"]
        sid=g["segment_id"]
        rows=[]
        keys=set()
        why="terminal"
        for r in g["rows"]:
            key=state_key(e,r)
            if key in seen or key in keys:
                why="state_seen"
                break
            keys.add(key)
            src,i=refs.get(pose_key(e,r),(sid,r["step_id"]))
            rows.append(record(k,r,src,i,kind,sid))
        # Manual review of the two novel views found missing wall/floor materials.
        # Keep the full audit, never use these observations in an SFT experiment.
        if sid=="aug_204_2":
            why="render_review"
            rows=[]
        if len(used[kind])+len(rows)>cap[kind]:
            why="budget"
            rows=[]
        if rows:
            used[kind].extend(rows)
            seen.update(keys)
        detail.append(dict(segment=sid,kind=kind,parent=k,full=len(g["rows"]),kept=len(rows),
                           reason=why,live=sum(r["source"]==sid for r in rows)))
    return used,detail


def protected(eps,traces):
    keep=set()
    for key in ("scene","goal_object_type","template_id"):
        by=defaultdict(list)
        for k in sorted(traces):
            by[eps[k][key]].append(k)
        for ks in by.values():
            keep.add(ks[0])
    for k,rs in traces.items():
        if stops(rs)["B"]==len(rs)-1:
            keep.add(k)
    return keep


def remove(eps,traces,target,exclude,seed):
    """Seeded exact subset sum, stratified by layout. Retain entire clean episodes."""
    if target==0:
        return set()
    groups=defaultdict(list)
    for k in sorted(traces):
        if k not in exclude:
            groups[eps[k]["scene"]].append(k)
    rng=random.Random(seed)
    for ks in groups.values():
        rng.shuffle(ks)
    order=sorted(((i+rng.random())/len(ks),k) for ks in groups.values() for i,k in enumerate(ks))
    mask=(1<<(target+1))-1
    dp=1
    parents={}
    for _,k in order:
        n=len(traces[k])
        new=((dp<<n)&mask)&~dp
        dp|=new
        while new:
            bit=new & -new
            parents[bit.bit_length()-1]=k
            new-=bit
        if target in parents:
            break
    if target not in parents:
        raise ValueError(f"no whole-episode replacement for {target}")
    chosen=set()
    while target:
        k=parents[target]
        assert k not in chosen
        chosen.add(k)
        target-=len(traces[k])
    return chosen


def experiments(eps,traces,extra,out,partial=False):
    n=sum(map(len,traces.values()))
    base={p:{k:[record(k,r,k,r["step_id"],"clean",k) for r in label_rows(rs,p)]
           for k,rs in traces.items()} for p in "ABC"}
    # Retain candidate order to allow exact per-line comparison with Phase 1.
    keys=[k for k in eps if k in traces]
    used,detail=corrections(eps,traces,extra,dict(collision=round(n*.10),deviation=round(n*.08)))
    if detail:
        csv_out(out/"windows.csv",detail)
    protect=protected(eps,traces)
    reserved=protect|{r["parent"] for rows in used.values() for r in rows}
    collision=used["collision"]
    deviation=used["deviation"]
    rem_c=remove(eps,traces,len(collision),reserved,498)
    rem_d=remove(eps,traces,len(deviation),reserved|rem_c,499)
    def flat(p,drop=frozenset()):
        return [r for k in keys if k not in drop for r in base[p][k]]
    cases={"M0":flat("A"),"M1":flat("A",rem_c)+collision,"M2":flat("A",rem_d)+deviation,
           "M3":flat("A",rem_c|rem_d)+collision+deviation,"M4":flat("B"),"M5":flat("C")}
    for i in (4,5):
        target=len(cases[f"M{i}"])
        cases[f"A_match_M{i}"]=flat("A",remove(eps,traces,n-target,protect,498+i))
    totals=[]
    by=[]
    for name,rows in cases.items():
        assert len(rows)==n if name in ("M0","M1","M2","M3") else len(rows)<=n
        assert all(eps[r["parent"]]["split"]=="train" and len(r["history"])<=4 for r in rows)
        assert len(rows)+4016<=15000
        assert len({(r["segment"],r["step"]) for r in rows})==len(rows)
        a=Counter(r["label"] for r in rows)
        g=Counter(r["kind"] for r in rows)
        parents={r["parent"] for r in rows}
        assert {eps[k]["scene"] for k in parents}=={eps[k]["scene"] for k in traces}
        assert {eps[k]["goal_object_type"] for k in parents}=={eps[k]["goal_object_type"] for k in traces}
        totals.append(dict(name=name,train=len(rows),total=len(rows)+4016,clean=g["clean"],
            collision=g["collision"],deviation=g["deviation"],new_images=sum(r["source"].startswith("aug_") for r in rows),
            layouts=len({eps[k]["scene"] for k in parents}),goals=len({eps[k]["goal_object_type"] for k in parents}),
            **{v:a[u] for u,v in NAMES.items()},
            four_forward=sum(r["history"]==[F]*4 for r in rows),
            four_forward_F=sum(r["history"]==[F]*4 and r["label"]==F for r in rows)))
        for key in ("scene","goal_object_type","room_type","template_id"):
            c=Counter(eps[r["parent"]][key] for r in rows)
            for v,num in sorted(c.items()):
                by.append(dict(name=name,group=key,value=v,n=num,share=round(num/len(rows),6)))
    csv_out(out/"variants.csv",totals)
    csv_out(out/"variant_groups.csv",by)
    csv_out(out/"replacement.csv",[dict(parent=k,protected=int(k in protect),
            replaced_for_collision=int(k in rem_c),replaced_for_deviation=int(k in rem_d),
            clean_steps=len(traces[k])) for k in keys])
    compressed(out/"training_index.jsonl.gz",(dict(experiment=x,**r) for x,rows in cases.items() for r in rows))
    return cases


if __name__ == "__main__":
    import argparse
    from recovery_audit import read, RESULT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("aug", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.resolve() == RESULT.resolve():
        parser.error("Use a separate directory for repeated runs")
    args.out.mkdir(parents=True, exist_ok=True)
    experiments(*read(args.source, args.aug), args.out)
