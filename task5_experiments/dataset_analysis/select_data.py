"""Build a conservative 15,000-decision split, without consulting model outcomes."""
from collections import Counter, defaultdict
import csv
import json
import random
import math
from pathlib import Path
import argparse
import zipfile

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
DATA=ROOT/"data"


def load():
    rows=[json.loads(s) for s in (ROOT/"task5_experiments/baseline_analysis/results/no_teleport.jsonl").read_text().splitlines()]
    assert len({x["episode_id"] for x in rows})==len(rows) and not any(x["teleports_used"] for x in rows)
    return rows


def select(rows):
    train=[r for r in rows if r["split"]=="train"]
    needed=sum(r["num_samples"] for r in rows)-15000
    counts=Counter(x["goal_object_type"] for x in train)
    layout_counts=Counter(x["scene"] for x in train)
    groups=defaultdict(list)
    for r in train:
        ep=json.loads((DATA/r["json"]).read_text())
        goal=ep["goal_position"]
        first=next(i for i,frame in enumerate(ep["frames"])
                   if math.hypot(frame["pose"]["x"]-goal["x"],frame["pose"]["z"]-goal["z"])<=1.5)
        if (counts[r["goal_object_type"]]>=10 and layout_counts[r["scene"]]>=9
                and ep["labels"][first]!="Done"):
            groups[r["scene"]].append(r)
    rng=random.Random(498)
    # At most one removal per layout. Protect every episode of sparse training goals.
    # Choose the closest match on training marginals among seeded feasible draws.
    cols=[("room",lambda r:(int(r["scene"][9:])-1)//100),
          ("goal",lambda r:r["goal_object_type"]),
          ("length",lambda r:sum(r["num_move_actions"]>x for x in (9,14,19)))]
    templates={x["episode_id"]:json.loads((DATA/x["json"]).read_text())["template_id"] for x in train}
    cols.append(("template",lambda r:templates[r["episode_id"]]))
    strata={r["episode_id"]:[(n,f(r)) for n,f in cols] for r in train}
    totals=Counter(k for r in train for k in strata[r["episode_id"]])
    best=None
    scenes=sorted(groups)
    for _ in range(30000):
        draw=[rng.choice(groups[sc]) for sc in rng.sample(scenes,68)]
        if sum(r["num_samples"] for r in draw)!=needed:
            continue
        freq=Counter(k for r in draw for k in strata[r["episode_id"]])
        score=sum(abs(freq[k]-n*len(draw)/len(train)) for k,n in totals.items())
        if best is None or score<best[0]:
            best=(score,{r["episode_id"] for r in draw})
    if best is None:
        raise ValueError("Cannot satisfy the target with this version of the input")
    selected=[r for r in rows if r["episode_id"] not in best[1]]
    assert sum(r["num_samples"] for r in selected)==15000
    for key in ("scene","goal_object_type"):
        assert {r[key] for r in selected if r["split"]=="train"}=={r[key] for r in train}
    assert [r for r in selected if r["split"]!="train"]==[r for r in rows if r["split"]!="train"]
    return selected


def nested(rows):
    by_scene=defaultdict(list)
    rng=random.Random(498)
    for r in rows:
        if r["split"]=="train":
            by_scene[r["scene"]].append(r)
    # Draw whole episodes within each layout. Keep at least one example per goal.
    for name in sorted(by_scene):
        rng.shuffle(by_scene[name])
    order=sorted([((i+.5)/len(group), rng.random(),r) for group in by_scene.values() for i,r in enumerate(group)])
    chosen=set()
    goals=set()
    for _,_,r in order:
        if r["goal_object_type"] not in goals:
            goals.add(r["goal_object_type"])
            chosen.add(r["episode_id"])
    total=sum(x["num_samples"] for _,_,x in order)
    size=sum(x["num_samples"] for _,_,x in order if x["episode_id"] in chosen)
    subsets=[]
    for frac in (.5,.75,1):
        for _,_,r in order:
            if r["episode_id"] in chosen:
                continue
            if abs(size-total*frac)>abs(size+r["num_samples"]-total*frac):
                chosen.add(r["episode_id"])
                size+=r["num_samples"]
        assert {r["scene"] for r in rows if r["episode_id"] in chosen}==set(by_scene)
        subsets.append(set(chosen))
        print(frac,len(chosen),size)
    assert size==total
    return subsets


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--archive",type=Path)
    args=p.parse_args()
    rows=load()
    selected=select(rows)
    sub=nested(selected)
    dest=HERE/"candidate.jsonl"
    dest.write_text("".join(json.dumps(r)+"\n" for r in selected))
    with (HERE/"selection.csv").open("w",newline="") as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow(["episode_id","split","scene","goal","steps","train_50","train_75","train_100","keep"])
        for r in rows:
            eid=r["episode_id"]
            w.writerow([eid,r["split"],r["scene"],r["goal_object_type"],r["num_samples"],
                        *[int(eid in s) for s in sub],int(eid in sub[-1] or r["split"]!="train")])
    if args.archive:
        with zipfile.ZipFile(args.archive,"x",zipfile.ZIP_DEFLATED,compresslevel=1) as z:
            z.write(dest,"data_v4/episodes.jsonl")
            for r in selected:
                ep=json.loads((DATA/r["json"]).read_text())
                for rel in [r["json"]]+[x["file"] for x in ep["frames"]]:
                    z.write(DATA/rel,"data_v4/"+rel)


if __name__=="__main__":
    main()
