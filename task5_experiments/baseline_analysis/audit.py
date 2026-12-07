"""Rebuild manifests from episode JSON, reconcile the index and produce a Task 2 archive."""
import argparse
import csv
import hashlib
import json
import sys
import zipfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "navgen"))
import constants as C
import instructions as I


def check(ok, location):
    if not ok:
        raise ValueError(f"Dataset mismatch: {location}")


def build(data):
    # Preserve the original order, which is also the offline prediction order.
    index = [json.loads(s) for s in (data/"episodes.jsonl").read_text().splitlines()]
    paths = {f.relative_to(data).as_posix() for f in (data/"episodes").glob("*/*.json")}
    check(len(index) == len(paths) and {x["json"] for x in index} == paths, "episode inventory")
    episodes, images, digests, scenes = {}, set(), {}, {}
    for row in index:
        name, split = row["episode_id"], row["split"]
        check(name not in episodes and row["json"] == f"episodes/{split}/{name}.json", name)
        ep = json.loads((data/row["json"]).read_text())
        scene = ep["scene"]
        check(C.split_of(scene) == split == scenes.setdefault(scene, split), scene)
        check(C.room_type(scene) == ep["room_type"] and ep["template_id"] in I.eligible_template_ids(split), name)
        check(I.make_instruction(ep["goal_object_type"], ep["template_id"]) == ep["instruction"], name)
        actions = ep["labels"]
        check(len(actions) == len(ep["frames"]) == ep["num_frames"] and
              ep["num_move_actions"] == actions.count(C.MOVE) and ep["success"] and
              set(actions) <= C.ACTION_SET and actions[-1] == C.DONE and actions.count(C.DONE) == 1, name)
        rebuilt = {k:ep[k] for k in ("episode_id","scene","split","instruction","goal_object_type",
                   "num_move_actions","teleports_used","goal_visible_at_end")}
        rebuilt.update(num_samples=len(actions), json=row["json"])
        check(all(row[k] == v for k,v in rebuilt.items()), name)
        for i, frame in enumerate(ep["frames"]):
            path = f"frames/{name}/{i:03}.jpg"
            check(frame["step"] == i and frame["file"] == path and path not in images, path)
            images.add(path)
            digest = hashlib.sha256((data/path).read_bytes()).digest()
            check(digests.setdefault(digest, split) == split, f"duplicate image across splits: {path}")
        episodes[name] = (ep,rebuilt)
    check(images == {p.relative_to(data).as_posix() for p in (data/"frames").glob("*/*.jpg")}, "JPEG inventory")
    return list(episodes.values())


def stats(items):
    out = {}
    for s in ["train","val","test","heldout","all"]:
        eps = [e for e,_ in items if s == "all" or e["split"] == s]
        counts = Counter(a for e in eps for a in e["labels"])
        out[s] = dict(scenes=len({e["scene"] for e in eps}), episodes=len(eps), decisions=counts.total(),
                      teleports=sum(e["teleports_used"] for e in eps), actions=dict(counts))
    return out


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--data",type=Path,default=ROOT/"data")
    ap.add_argument("--out",type=Path,default=ROOT/"task5_experiments/baseline_analysis/results")
    ap.add_argument("--clean-zip",type=Path,help="New ZIP path for prepare_dataset.py, no original files modified")
    a=ap.parse_args()
    items=build(a.data)
    clean=[pair for pair in items if not pair[0]["teleports_used"]]
    a.out.mkdir(exist_ok=True,parents=True)
    summary={}
    for name, subset in (("full",items),("no_teleport",clean)):
        summary[name]=stats(subset)
        print(name,summary[name]["all"])
        (a.out/f"{name}.jsonl").write_text("".join(json.dumps(row)+"\n" for _,row in subset))
    (a.out/"counts.json").write_text(json.dumps(summary,indent=2)+"\n")
    with (a.out/"repairs.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(items[0][1]),lineterminator="\n")
        w.writeheader()
        w.writerows(row for _,row in items if row["teleports_used"])
    if a.clean_zip:
        with zipfile.ZipFile(a.clean_zip,"x",compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
            z.write(a.out/"no_teleport.jsonl","data_v4/episodes.jsonl")
            for e,row in clean:
                for file in [row["json"]]+[x["file"] for x in e["frames"]]:
                    z.write(a.data/file,"data_v4/"+file)


if __name__=="__main__":
    main()
