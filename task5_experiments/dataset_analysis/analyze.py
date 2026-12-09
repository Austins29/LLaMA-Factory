"""Training coverage versus existing offline and fixed-action results. No model selection."""
from collections import Counter,defaultdict
import csv
import gzip
import json
import math
import statistics
from select_data import HERE, ROOT, DATA

PREV=ROOT/"task5_experiments/baseline_analysis/results"
F,L,R,D="MoveAhead","RotateLeft","RotateRight","Done"


def table(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def save(name,rows):
    with (HERE/name).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def length(e):
    return ("04-09","10-14","15-19","20-25")[sum(e["num_move_actions"]>n for n in (9,14,19))]


def dist(a,b):
    return math.hypot(a["x"]-b["x"],a["z"]-b["z"])


def describe(tag,s,eps):
    labels=Counter()
    hist=Counter()
    near=Counter()
    first=Counter()
    delays=[]
    flags=Counter()
    failures=Counter()
    for e in eps:
        y=e["labels"]
        poses=[frame["pose"] for frame in e["frames"]]
        ds=[dist(x,e["goal_position"]) for x in poses]
        k=next(i for i,d in enumerate(ds) if d<=1.5)
        first[y[k]]+=1
        delays.append(len(y)-1-k)
        for i,(a,d) in enumerate(zip(y,ds)):
            labels[a]+=1
            if d<=1.5:
                near[a]+=1
            if 1.5<d<=2:
                flags['just_outside']+=1
            if i and y[i-1]==F:
                flags["post_forward"]+=1
                if a in (L,R):
                    flags["forward_turn"]+=1
                if dist(poses[i-1],poses[i])<.01:
                    failures[a]+=1
            if y[max(0,i-4):i]==[F]*4:
                hist[a]+=1
        flags["left_after_entry"]+=any(d>1.5 for d in ds[k:])
        flags["initial_turn"]+=y[0] in (L,R)
        flags["terminal_turn"]+=y[-2] in (L,R)
        flags["double_turn_eps"]+=any(b==a and a in (L,R) for a,b in zip(y,y[1:]))
    return dict(version=tag,split=s,n=len(eps),steps=labels.total(),scenes=len({e["scene"] for e in eps}),
         goals=len({e["goal_object_type"] for e in eps}),F=labels[F],L=labels[L],R=labels[R],D=labels[D],
         first_turn=flags["initial_turn"],turn_before_done=flags["terminal_turn"],double_turn_eps=flags["double_turn_eps"],
         after_F=flags["post_forward"],after_F_turn=flags["forward_turn"],after_FFFF=hist.total(),
         FFFF_F=hist[F],FFFF_L=hist[L],FFFF_R=hist[R],FFFF_D=hist[D],within_1_5=near.total(),
         near_forward=near[F],near_turn=near[L]+near[R],near_done=near[D],first_entry_done=first[D],
         first_entry_forward=first[F],median_entry_extra=statistics.median(delays),
         steps_if_stop_at_entry=labels.total()-sum(delays),left_after_entry=flags["left_after_entry"],between_1_5_and_2=flags["just_outside"],
         after_stationary_forward=failures.total(),repair_eps=sum(bool(e["teleports_used"]) for e in eps))


def main():
    versions={}
    for name,path in [("original",PREV/"full.jsonl"),("clean",PREV/"no_teleport.jsonl"),("candidate",HERE/"candidate.jsonl")]:
        versions[name]=[json.loads((DATA/json.loads(line)["json"]).read_text()) for line in path.read_text().splitlines()]
    sel=table(HERE/"selection.csv")
    summary=[]
    strata=[]
    groups={"room":lambda e:e["room_type"],"goal":lambda e:e["goal_object_type"],
            "template":lambda e:str(e["template_id"]),"moves":length,"scene":lambda e:e["scene"]}
    for version,eps in versions.items():
        for s in ("train","val","test","heldout"):
            sub=[e for e in eps if e["split"]==s]
            summary.append(describe(version,s,sub))
            for dim,fn in groups.items():
                for value in sorted(set(map(fn,sub))):
                    group=[e for e in sub if fn(e)==value]
                    acts=Counter(a for e in group for a in e["labels"])
                    strata.append(dict(version=version,split=s,group=dim,value=value,n=len(group),steps=acts.total(),
                          scenes=len({e["scene"] for e in group}),mean_moves=round(acts[F]/len(group),3),
                          forward=acts[F],left=acts[L],right=acts[R],done=acts[D]))
    for frac in (50,75):
        subset={x["episode_id"] for x in sel if x[f"train_{frac}"]=="1"}
        summary.append(describe(f"candidate_{frac}","train",[e for e in versions["candidate"] if e["episode_id"] in subset]))
    save("coverage.csv",summary)
    save("strata.csv",strata)
    online={r["episode_id"]:r for r in table(PREV/"replay.csv")}
    cases={e["episode_id"]:e for e in versions["original"] if e["split"]=="heldout"}
    assert set(cases)==set(online)
    outcomes=[]
    for dim,fn in groups.items():
        for value in sorted(set(map(fn,cases.values()))):
            keys=[k for k,e in cases.items() if fn(e)==value]
            group=[online[k] for k in keys]
            ex=[cases[k] for k in keys]
            outcomes.append(dict(group=dim,value=value,n=len(keys),expert_mean_moves=round(statistics.mean(e["num_move_actions"] for e in ex),2),
               success=sum(r["success"]=="True" for r in group),reach=sum(bool(r["first_in_range"]) for r in group),
               stopped=sum(r["stopped"]=="True" for r in group),blocked_episodes=sum(int(r["blocked"])>0 for r in group),
               blocked=sum(int(r["blocked"]) for r in group)))
    save("closed_groups.csv",outcomes)
    conditional=[]
    for s in ["val","heldout"]:
        for model in ("base_model","final"):
            pred={(x["episode_id"],int(x["step"])):x["prediction"] for x in table(PREV/f"{model}_{s}_indexed.csv")}
            bins=defaultdict(Counter)
            for e in versions["original"]:
                if e["split"]!=s:
                    continue
                y=e["labels"]
                ds=[dist(x["pose"],e["goal_position"]) for x in e["frames"]]
                entry=next(i for i,d in enumerate(ds) if d<=1.5)
                for i,a in enumerate(y):
                    cond=["all",a,"near" if ds[i]<=1.5 else "outside"]
                    if not i:
                        cond.append("first")
                    if i==entry:
                        cond.append("entry")
                    if i and y[i-1]==F:
                        cond.append("F_to_"+("turn" if a in (L,R) else a))
                    if y[max(0,i-4):i]==[F]*4:
                        cond.extend(["FFFF","FFFF_to_"+("turn" if a in (L,R) else a)])
                    if a==D:
                        cond.append("done_after_"+("turn" if y[i-1] in (L,R) else "F"))
                    for b in cond:
                        p=pred[e["episode_id"],i]
                        bins[b][p]+=1
                        bins[b]["n"]+=1
                        bins[b]["correct"]+=int(p==a)
            for b,c in bins.items():
                conditional.append(dict(split=s,model=model,condition=b,n=c["n"],correct=c["correct"],
                          pred_F=c[F],pred_L=c[L],pred_R=c[R],pred_D=c[D]))
    save("offline.csv",conditional)
    traces=defaultdict(list)
    with gzip.open(PREV/"steps.jsonl.gz","rt") as f:
        for r in map(json.loads,f):
            traces[r["episode_id"]].append(r)
    assert set(traces)==set(cases)
    c=Counter()
    for k,steps in traces.items():
        y=[r["action"] for r in steps]
        ids=[i for i,r in enumerate(steps) if r["blocked"]]
        for i,r in enumerate(steps):
            c["decisions"]+=1
            if y[max(0,i-4):i]==[F]*4:
                c["after_FFFF"]+=1
                c["FFFF_forward"]+=r["action"]==F
                c["FFFF_blocked"]+=r["blocked"]
            if i and steps[i-1]["blocked"]:
                c["after_block"]+=1
                c["after_block_forward"]+=r["action"]==F
                c["after_block_repeat_failure"]+=r["blocked"]
            if r["before"]["distance"]<=1.5:
                c["near_decisions"]+=1
                c["near_stop"]+=r["action"]==D
        if ids:
            c["first_block"]+=1
            nxt=steps[ids[0]+1:ids[0]+4]
            if nxt:
                c["first_with_next"]+=1
                c["first_repeat_forward"]+=nxt[0]["action"]==F
            if len(nxt)==3:
                c["first_with_three"]+=1
                c["moved_within_three"]+=any(dist(x["before"]["pose"],x["after"]["pose"])>.01 for x in nxt)
    (HERE/"rollout.json").write_text(json.dumps(dict(c),indent=2)+"\n")
    repetition=[]
    for run in ("base_model","finetuned"):
        episodes=table(ROOT/f"task4_eval/runs/{run}/episodes.csv")
        actions=[x["actions"].split() for x in episodes]
        repetition.append(dict(run=run,episodes=len(actions),steps=sum(map(len,actions)),
            adjacent_pairs=sum(len(t)-1 for t in actions),
            same_adjacent=sum(a==b for t in actions for a,b in zip(t,t[1:])),
            tail_30_forward=sum(t[-30:]==[F]*30 for t in actions),
            forward_attempts=sum(t.count(F) for t in actions),
            blocked=sum(int(x["blocked_moves"]) for x in episodes)))
    save("repetition.csv",repetition)


if __name__=="__main__":
    main()
