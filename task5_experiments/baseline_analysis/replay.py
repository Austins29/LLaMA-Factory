"""Replay archived actions, with no VLM, and check the logged aggregates."""
from pathlib import Path
import argparse
import json
import csv
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/"task5_experiments/evaluation"))
from closed_loop import Sim, run_episode, load_episodes, ACTIONS

DEMO = ["fp329_00000","fp229_00003","fp228_00005","fp430_00004"]


class Fixed:
    name = "action_replay"

    def __init__(self, actions):
        self.actions = actions

    def reset(self, ep):
        pass

    def act(self, image, instruction, history):
        action = self.actions[len(history)]
        return action, action


def summarize(ep, record, trace, expected):
    def first(fn):
        return next((x["step"] for x in trace if fn(x)),None)
    entry = first(lambda x:x["after"]["distance"] <= 1.5)
    diff = first(lambda x:x["action"] != x["expert_at_same_index"])
    block = first(lambda x:x["blocked"])
    result = dict(episode_id=ep["episode_id"], steps=len(trace), first_action_difference=diff,
                  first_block=block, first_in_range_after=entry,
                  first_visible_after=first(lambda x:x["after"]["visible"]),
                  blocked_moves=record["blocked_moves"],final_dist=record["final_dist"],
                  min_dist=record["min_dist"],stopped=record["stopped"],start_diff=record["start_frame_diff"])
    if expected:
        keys = ("steps","blocked_moves","final_dist","min_dist","stopped")
        result["mismatches"] = [k for k in keys if str(record[k])!=expected[k] and
            (k not in ("final_dist","min_dist") or abs(record[k]-float(expected[k]))>0.0010001)]
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--mode", choices=["finetuned","repairs","val-starts","heldout-starts"], default="finetuned")
    p.add_argument("--only", nargs="+")
    p.add_argument("--no-frames", action="store_true",help="retain only start PNG and all step metrics")
    a=p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    data=ROOT/"data"
    rows={}
    if a.mode=="finetuned":
        with (ROOT/"task4_eval/runs/finetuned/episodes.csv").open() as f:
            rows={x["episode_id"]:x for x in csv.DictReader(f)}
        order=list(dict.fromkeys(DEMO+list(rows)))
        episodes={e["episode_id"]:e for e in load_episodes(data,"heldout")}
        if set(episodes)!=set(rows):
            raise ValueError("Episode sets differ")
    else:
        splits=["train","test"] if a.mode=="repairs" else [a.mode.split("-")[0]]
        episodes={e["episode_id"]:e for s in splits for e in load_episodes(data,s)
                  if a.mode!="repairs" or e["teleports_used"]}
        order=list(episodes)
    if a.only:
        if not set(a.only)<=set(order):
            raise ValueError("unknown episode")
        order=a.only
    config=dict(mode=a.mode,save_frames=not a.no_frames)
    meta=a.out/"mode.json"
    if meta.exists() and json.loads(meta.read_text())!=config:
        raise ValueError("Use separate folders for each replay mode.")
    meta.write_text(json.dumps(config))
    path=a.out/"replay.jsonl"
    done={json.loads(l)["episode_id"] for l in path.read_text().splitlines()} if path.exists() else set()
    todo=[i for i in order if i not in done]
    if not todo:
        return
    sim=Sim(episodes[todo[0]]["scene"])
    try:
        for i in todo:
            ep=episodes[i]
            actions=rows[i]["actions"].split() if rows else ep["labels"]
            if a.mode.endswith("-starts"):
                # Synthetic terminator solely to save the initial view. Never score this mode.
                actions=["Done"]
            if not actions or not set(actions)<=set(ACTIONS) or "Done" in actions[:-1]:
                raise ValueError(i)
            rec=run_episode(sim,Fixed(actions),ep,len(actions),4,data,trace_dir=a.out/"traces",save_frames=not a.no_frames)
            trace=[json.loads(l) for l in (a.out/"traces"/i/"steps.jsonl").read_text().splitlines()]
            out=summarize(ep,rec,trace,rows.get(i)) if not a.mode.endswith("-starts") else dict(episode_id=i,start_diff=rec["start_frame_diff"])
            with path.open("a") as f:
                f.write(json.dumps(out)+"\n")
            print(out,flush=True)
    finally:
        sim.close()


if __name__=="__main__":
    main()
