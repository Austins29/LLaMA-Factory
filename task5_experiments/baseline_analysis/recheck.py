"""Isolate the recorded mismatches. Record object and agent motion separately."""
import csv
import json
from pathlib import Path
from replay import Sim, ROOT
from simenv import find_object


def main():
    out = ROOT/"task5_experiments/baseline_analysis/results"
    ids = json.loads((out/"replay.json").read_text())["mismatch_ids"]
    with (ROOT/"task4_eval/runs/finetuned/episodes.csv").open() as f:
        archived = {r["episode_id"]:r for r in csv.DictReader(f)}
    runs = []
    for k in ids:
        ep = json.loads((ROOT/f"data/episodes/heldout/{k}.json").read_text())
        sim = Sim(ep["scene"])
        try:
            for trial in range(2):
                sim.reset(ep["scene"],ep["start_pose"],ep["goal_object_id"])
                states = []
                for i,action in enumerate(archived[k]["actions"].split()):
                    ok = None
                    if action!="Done":
                        _,_,ok = sim.step(action)
                    states.append(dict(step=i,action=action,ok=ok,pose=sim.pose(),distance=sim.goal_dist(),
                               goal=find_object(sim.event,ep["goal_object_id"])["position"]))
                row = dict(episode_id=k,trial=trial+1,final_m=states[-1]["distance"],
                      min_m=min(s["distance"] for s in states),
                      blocked=sum(s["action"]=="MoveAhead" and s["ok"] is False for s in states))
                print(row,flush=True)
                runs.append(dict(**row,states=states))
        finally:
            sim.close()
    (out/"recheck.jsonl").write_text("".join(json.dumps(r)+"\n" for r in runs))


if __name__ == "__main__":
    main()
