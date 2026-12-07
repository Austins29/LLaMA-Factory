"""Post-hoc diagnostics. These outputs are never imported by the data sampler."""
from collections import Counter,defaultdict
import csv
import gzip
import json
from pathlib import Path
import re
from recovery_audit import RESULT,csv_out
from replay_train import F,L,R,D,ROOT,C
from variants import state_key


def log_summary(episodes,policy):
    # Keep every original action until a qualifying pre-decision state, including
    # any earlier premature Done. No credit for an unobserved step at the time limit.
    stats=Counter()
    for rows in episodes.values():
        steps=0
        blocks=0
        done=False
        for r in rows:
            steps+=1
            near=r["before"]["distance"]<=C.SUCCESS_DIST
            would_stop=near and (policy=="B" or policy=="C" and r["before"]["visible"])
            if r["action"]==D or would_stop:
                done=True
                stats.update(dict(success=int(near),premature=int(not near),override=int(r["action"]!=D)))
                break
            blocks+=int(r["blocked"])
        stats.update(dict(episodes=1,steps=steps,blocked=blocks,timeouts=int(not done)))
    return dict(policy=policy,**{k:stats[k] for k in ["episodes","success","premature","timeouts","override","steps","blocked"]})


def old_logs(out):
    logs=defaultdict(list)
    with gzip.open(ROOT/"task5_experiments/baseline_analysis/results/steps.jsonl.gz") as f:
        for x in f:
            r=json.loads(x)
            logs[r["episode_id"]].append(r)
    for rs in logs.values():
        assert [x["step"] for x in rs]==list(range(len(rs)))
    rows=[log_summary(logs,p) for p in "ABC"]
    assert rows[0]["steps"]==2810 and rows[0]["success"]==15 and rows[0]["episodes"]==72
    csv_out(out/"historical_ceiling.csv",rows)
    return rows


def obstacle(error):
    # Keep the simulator collider string. No geometric assumptions for ambiguous cases.
    text=error.split(" is blocking")[0].strip()
    lower=text.lower()
    if "doorframe" in lower or "door frame" in lower:
        return "doorframe"
    if "wall" in lower:
        return "wall"
    if any(k in lower for k in ("table","sofa","chair","bed","shelf","cabinet","countertop",
        "desk","drawer","ottoman","shelving","dresser","stool","bookcase","couch")):
        return "furniture"
    return "other_or_unknown"


def ambiguity(eps,traces,extra,out):
    orig=defaultdict(set)
    for k,rs in traces.items():
        for r in rs:
            orig[state_key(eps[k],r)].add(r["expert_action"])
    data=[]
    for t in extra:
        for g in t["segments"]:
            k=g["parent"]
            start=traces[k][g["branch_step"]]
            post=g["rows"][0]
            before=state_key(eps[k],start)
            after=state_key(eps[k],post)
            collision=g["kind"]=="collision"
            data.append(dict(segment=g["segment_id"],kind=g["kind"],style=g["style"],
                collider=obstacle(g["injected"][0]["error"]) if collision else "",
                repeats=len(g["injected"]),history_unchanged=int(start["history"]==post["history"]),
                unchanged_state=int(before==after),matched_clean=int(after in orig),
                conflict_clean=int(after in orig and post["expert_action"] not in orig[after]),
                first_action=post["expert_action"],recovered_forward_3=int(any(r["expert_action"]==F for r in g["rows"][:3])),
                near=int(post["in_range"]),terminal_first=int(post["expert_action"]==D)))
    csv_out(out/"ambiguity.csv",data)
    summary=dict(clean_states=len(orig),clean_conflicting=sum(len(v)>1 for v in orig.values()),
        colliders=Counter(x["collider"] for x in data if x["kind"]=="collision"))
    for kind in ("collision","deviation"):
        sub=[x for x in data if x["kind"]==kind]
        summary[kind]={q:sum(x[q] for x in sub) for q in ("unchanged_state","matched_clean","conflict_clean",
                                    "recovered_forward_3","near","terminal_first")}
    (out/"ambiguity.json").write_text(json.dumps(summary,indent=2)+"\n")
    return summary


def source_check(traces,out):
    groups=defaultdict(list)
    for k,rs in traces.items():
        groups[k.split("_")[0]].extend(rs)
    details=[]
    for scene,rs in sorted(groups.items()):
        r=max(rs,key=lambda x:x["source_mae"])
        details.append(dict(scene=scene,steps=len(rs),over10=sum(x["source_mae"]>10 for x in rs),
                  mean=round(sum(x["source_mae"] for x in rs)/len(rs),4),max=r["source_mae"],
                  episode=r["episode_id"],step=r["step_id"]))
    csv_out(out/"rendering.csv",details)


if __name__=="__main__":
    import argparse
    from recovery_audit import read
    p=argparse.ArgumentParser()
    p.add_argument("source",type=Path)
    p.add_argument("aug",type=Path)
    p.add_argument("--out",type=Path,default=RESULT)
    p.add_argument("--partial",action="store_true")
    args=p.parse_args()
    assert not args.partial or args.out!=RESULT
    args.out.mkdir(exist_ok=True,parents=True)
    eps,traces,extra=read(args.source,args.aug,args.partial)
    print(old_logs(args.out))
    print(ambiguity(eps,traces,extra,args.out))
    source_check(traces,args.out)
