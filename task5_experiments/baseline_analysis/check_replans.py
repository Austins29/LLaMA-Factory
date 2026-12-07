"""Compare unassisted expert replay with replanning at previously repaired starts."""
import argparse
import sys
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"navgen"))
import replanning as gen
from simenv import SimEnv, find_object, is_success, planar_dist, pose_of


def main():
    files=[ROOT/"data"/x["json"] for x in map(json.loads,(ROOT/"data/episodes.jsonl").read_text().splitlines()) if x["teleports_used"]]
    parser=argparse.ArgumentParser()
    parser.add_argument("--examples",type=Path,help="new directory for valid corrected examples")
    parser.add_argument("--out",type=Path,required=True,help="New JSONL path")
    parser.add_argument("--exact-target-only",action="store_true")
    args=parser.parse_args()
    out=args.out
    out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists() and out.stat().st_size:
        raise FileExistsError("Use a fresh output path to keep the two protocols separate")
    env=None
    try:
        for file in files:
            e=json.loads(file.read_text())
            if env is None:
                env=SimEnv(e["scene"])
            env.reset(e["scene"])
            goal=e["goal_object_id"]
            event=env.teleport(e["start_pose"])
            if not event.metadata["lastActionSuccess"]:
                raise RuntimeError("Bad start")
            failed=[]
            for k,act in enumerate(e["labels"][:-1]):
                event=env.step(act)
                if not event.metadata["lastActionSuccess"]:
                    failed.append(k)
            rec=dict(episode_id=e["episode_id"],split=e["split"],original_failed_steps=failed,
                     original_success=is_success(event,goal),
                     original_dist=planar_dist(pose_of(event),find_object(event,goal)["position"]))
            path=[]
            for frame in e["frames"]:
                pos=frame["pose"]
                node=(round(pos["x"],2),round(pos["z"],2))
                if not path or node!=path[-1]:
                    path.append(node)
            env.graph()
            errors=[]
            result=gen.replay(env,path,e["start_pose"],dict(position=e["goal_position"],objectId=goal),
                              random.Random(42),failures=errors, exact_target_only=args.exact_target_only)
            rec["attempts"]=errors
            rec["new_valid"]=False
            if result:
                actions,frames,teleports,aligned=result
                last=env.controller.last_event
                rec.update(new_actions=actions+["Done"],teleports=teleports,visible=aligned,
                           new_dist=planar_dist(pose_of(last),find_object(last,goal)["position"]),
                           new_valid=bool(is_success(last,goal) and not teleports and aligned
                             and gen.C.MIN_MOVE_ACTIONS<=actions.count("MoveAhead")<=gen.C.MAX_MOVE_ACTIONS))
                if rec["new_valid"] and args.examples:
                    args.examples.mkdir(exist_ok=True,parents=True)
                    gen.save_episode(env,str(args.examples),e["episode_id"],e["scene"],e["split"],
                        e["instruction"],e["template_id"],dict(objectId=goal,objectType=e["goal_object_type"],
                        position=e["goal_position"]),e["start_pose"],actions,frames,teleports)
            with out.open("a") as f:
                f.write(json.dumps(rec)+"\n")
            print(rec["episode_id"],len(failed),rec["original_success"],len(errors),rec["new_valid"],flush=True)
    finally:
        if env:
            env.stop()


if __name__=="__main__":
    main()
