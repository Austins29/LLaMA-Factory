"""Reconcile full archives. Refuse incomplete or duplicate runs."""
from collections import Counter
import argparse
import csv
import gzip
import json
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/"task5_experiments/baseline_analysis/results"


def read(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f)) if path.suffix == ".csv" else [json.loads(line) for line in f]


def keyed(rows, expected=None):
    result = {r["episode_id"]: r for r in rows}
    if not rows or len(rows) != len(result) or (expected is not None and set(result) != set(expected)):
        raise ValueError("Empty, duplicate, or incomplete episode set")
    return result


def write(name, rows):
    with (OUT/name).open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def report(name, stats):
    print(json.dumps(stats, indent=2))
    (OUT/name).write_text(json.dumps(stats, indent=2)+"\n")


def test_run(path):
    episodes = keyed([r for r in read(OUT/"full.jsonl") if r["split"] == "test"])
    results = keyed(read(path/"episodes.jsonl"), episodes)
    rows = []
    for k, ep in episodes.items():
        r = results[k]
        if r["policy"] != "expert" or r["actions"] != json.loads((ROOT/"data"/ep["json"]).read_text())["labels"]:
            raise ValueError(f"Not an expert replay at {k}")
        rows.append(dict(episode_id=k, repairs=ep["teleports_used"], success=r["success_1_5"],
                         blocked=r["blocked_moves"], final_m=r["final_dist"], steps=r["steps"]))
    write("test_expert.csv", rows)
    stats = {}
    for name, subset in [("full", rows), ("clean", [r for r in rows if not r["repairs"]])]:
        stats[name] = dict(n=len(subset), successes=sum(r["success"] for r in subset),
                           blocked=sum(r["blocked"] for r in subset),
                           episodes_with_block=sum(r["blocked"]>0 for r in subset),
                           final_m_mean=statistics.mean(r["final_m"] for r in subset))
    report("test_expert.json", stats)


def order(first, block):
    if first is None:
        return "never_reached"
    if block is None:
        return "no_block"
    return "reach_first" if first < block else "block_first" if first > block else "same_step"


def full_replay(path):
    original = keyed(read(ROOT/"task4_eval/runs/finetuned/episodes.csv"))
    current = keyed(read(path/"replay.jsonl"), original)
    rows, all_steps, blocked = [], [], []
    for k, item in current.items():
        ref = original[k]
        folder = path/"traces"/k
        trace = read(folder/"steps.jsonl")
        if [x["action"] for x in trace] != ref["actions"].split() or len(trace) != item["steps"]:
            raise ValueError(f"Replay actions differ at {k}")
        for i, x in enumerate(trace):
            if x["step"] != i or x["episode_id"] != k or (i and x["before"] != trace[i-1]["after"]):
                raise ValueError(f"Discontinuous trace {k}/{i}")
            for frame in ("frame_before","frame_after"):
                if not x[frame] or not (folder/x[frame]).is_file():
                    raise ValueError(f"Missing observation {k}/{i}")
            if x["blocked"]:
                blocked.append(x)
        all_steps.extend(trace)
        entry = item["first_in_range_after"]
        if trace[0]["before"]["distance"] <= 1.5:
            entry = -1
        success = item["stopped"] and trace[-1]["after"]["distance"] <= 1.5
        mismatches = list(item["mismatches"])
        if success != (ref["success_1_5"]=="True"):
            mismatches.append("success")
        if (entry is not None) != (ref["oracle_success_1_5"]=="True"):
            mismatches.append("reached")
        rows.append(dict(episode_id=k, goal=ref["goal"], steps=len(trace),
             first_diff=item["first_action_difference"], first_block=item["first_block"],
             first_in_range=entry, first_visible=item["first_visible_after"],
             had_stop_opportunity=any(x["before"]["distance"]<=1.5 for x in trace),
             had_visible_opportunity=any(x["before"]["distance"]<=1.5 and x["before"]["visible"] for x in trace),
             order=order(entry,item["first_block"]), stopped=item["stopped"], success=success,
             blocked=item["blocked_moves"], archived_blocked=int(ref["blocked_moves"]),
             min_m=item["min_dist"], archived_min_m=float(ref["min_dist"]), final_m=item["final_dist"],
             archived_final_m=float(ref["final_dist"]), start_mae=item["start_diff"],
             archived_start_mae=float(ref["start_frame_diff"]), mismatches="|".join(mismatches)))
    write("replay.csv", rows)
    with gzip.GzipFile(OUT/"steps.jsonl.gz","wb",mtime=0) as f:
        for row in all_steps:
            f.write((json.dumps(row)+"\n").encode())
    misses = [r for r in rows if r["first_in_range"] is not None and not r["success"]]
    report("replay.json", dict(n=len(rows), steps=len(all_steps), blocked=len(blocked),
        blocked_episodes=sum(r["blocked"]>0 for r in rows),
        unchanged_pose=sum(x["before"]["pose"]==x["after"]["pose"] for x in blocked),
        zero_mae=sum(x["rgb_mae"]==0 for x in blocked), mae_under_one=sum(x["rgb_mae"]<1 for x in blocked),
        reached=sum(r["first_in_range"] is not None for r in rows), stopped=sum(r["stopped"] for r in rows),
        success=sum(r["success"] for r in rows), missed=len(misses), missed_stopped=sum(r["stopped"] for r in misses),
        missed_with_decision=sum(r["had_stop_opportunity"] for r in misses),
        missed_with_visible_decision=sum(r["had_visible_opportunity"] for r in misses),
        blocks_by_group={g:sum(r["blocked"] for r in rows if
                       ("success" if r["success"] else "miss" if r["first_in_range"] is not None else "far")==g)
                       for g in ("success","miss","far")},
        missed_order=Counter(r["order"] for r in misses), mismatch_ids=[r["episode_id"] for r in rows if r["mismatches"]],
        start_mae_over_10=[r["episode_id"] for r in rows if r["start_mae"]>10]))


def probes(path):
    summary, details = [], []
    archived = keyed(read(OUT/"final_starts.csv"))
    for split in ("heldout", "val"):
        data = {}
        for cond in ("jpeg", "rgb", "batch8", "merged", "fp32"):
            src = path/f"{split}_{cond}.jsonl"
            expected = json.loads(src.with_suffix(".config.json").read_text())["selection"]
            data[cond] = keyed(read(src), expected)
            if set(data[cond]) != set(data["jpeg"]):
                raise ValueError("Unpaired inputs")
        extra = path/f"{split}_recoded.jsonl"
        recoded = keyed(read(extra)) if extra.exists() else {}
        for k, base in data["jpeg"].items():
            details.append(dict(split=split, episode_id=k, label=base["label"], archive_offline=base["offline"],
                         archive_closed=base["closed"], recoded=recoded.get(k,{}).get("action"),
                         original_start_mae=archived[k]["start_frame_diff"] if split=="heldout" else None, rgb_mae=data["rgb"][k]["jpeg_mae"],
                         **{c:d[k]["action"] for c,d in data.items()}))
        for cond, items in data.items():
            changes = [k for k,x in items.items() if x["action"]!=data["jpeg"][k]["action"]]
            summary.append(dict(split=split,condition=cond,n=len(items),same_as_local_jpeg=len(items)-len(changes),
                      same_as_offline=sum(x["offline"]==x["action"] for x in items.values()),
                      same_as_closed=sum(x["closed"]==x["action"] for x in items.values()) if split=="heldout" else None,
                      valid=sum(x["valid"] for x in items.values()),changed="|".join(changes)))
    write("probe_cases.csv",details)
    write("probe_summary.csv",summary)
    print((OUT/"probe_summary.csv").read_text())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--replay",type=Path)
    p.add_argument("--test-expert",type=Path)
    p.add_argument("--probe",type=Path)
    opts = p.parse_args()
    if opts.test_expert:
        test_run(opts.test_expert)
    if opts.replay:
        full_replay(opts.replay)
    if opts.probe:
        probes(opts.probe)
