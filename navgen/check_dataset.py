"""Offline integrity check for a generated dataset.

Reads only the json + jpg files; no simulator, no GPU, no ai2thor. Run it after
every generation run and before handing data to the dataset step:

    python check_dataset.py --data /home/sky/ece498/data_v3

It answers three questions the generator cannot:
  1. Is every frame on disk a real render (not static noise / black)?
  2. Does every json reference resolve, and is every episode self-consistent?
  3. What does the dataset actually contain (splits, goals, action mix)?
"""

import argparse
import glob
import json
import os
import statistics
import sys

import numpy as np
from PIL import Image

import constants as C
import simenv
from simenv import analyse_frame


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--no-frames", action="store_true",
                    help="skip the pixel audit (fast, structure only)")
    ap.add_argument("--report", default=None,
                    help="write a json report here (default: <data>/integrity.json)")
    ap.add_argument("--show-bad", type=int, default=10,
                    help="how many offending episodes to print")
    ap.add_argument("--tile-noise-limit", type=float, default=None,
                    help="override TILE_NOISE_LIMIT (default 0.8); lower = stricter")
    ap.add_argument("--min-bad-region", type=int, default=None,
                    help="override MIN_BAD_REGION (default 8 contiguous tiles)")
    args = ap.parse_args()

    if args.tile_noise_limit is not None:
        simenv.TILE_NOISE_LIMIT = args.tile_noise_limit
        print("tile noise limit overridden to %.2f" % args.tile_noise_limit)
    if args.min_bad_region is not None:
        simenv.MIN_BAD_REGION = args.min_bad_region
        print("min bad region overridden to %d tiles" % args.min_bad_region)

    paths = sorted(glob.glob(os.path.join(args.data, "episodes", "*", "*.json")))
    if not paths:
        print("no episodes found under %s" % args.data)
        return 1

    issues = {}
    bad_ids = set()
    bad_episodes = []
    bad_frames = []
    n_frames = 0
    max_frac = 0.0
    max_region = 0
    frac_samples = []
    frac_rows = []
    samples = 0
    actions = {}
    by_split = {}
    by_room = {}
    goal_types = {}
    end_dists = []
    teleports = 0

    def note(key):
        issues[key] = issues.get(key, 0) + 1

    def fail(eid, key):
        note(key)
        bad_ids.add(eid)
        if len(bad_episodes) < 200:
            bad_episodes.append([eid, key])

    for path in paths:
        with open(path, encoding="utf-8") as f:
            rec = json.load(f)
        eid = rec.get("episode_id") or os.path.basename(path)[:-5]
        frames = rec.get("frames") or []
        labels = rec.get("labels") or []

        if not frames or not labels:
            fail(eid, "empty")
            continue
        if len(frames) != len(labels):
            fail(eid, "frame_label_count_mismatch")
        if labels[-1] != C.DONE:
            fail(eid, "last_label_not_done")
        unknown = [l for l in labels if l not in C.ACTION_SET]
        if unknown:
            fail(eid, "unknown_label")
        if not rec.get("success"):
            fail(eid, "not_success")
        if not rec.get("goal_visible_at_end"):
            fail(eid, "goal_invisible_at_end")

        moved = sum(1 for l in labels if l == C.MOVE)
        if moved != rec.get("num_move_actions", moved):
            fail(eid, "move_count_mismatch")
        if rec.get("start_pose") is None:
            fail(eid, "missing_start_pose")

        # frames: existence, then pixels
        broken = False
        for fr in frames:
            fp = os.path.join(args.data, fr["file"])
            if not os.path.exists(fp):
                fail(eid, "missing_frame_file")
                broken = True
                break
            if "pose" not in fr or "yaw" not in fr["pose"]:
                fail(eid, "frame_without_pose")
                broken = True
                break
            n_frames += 1
            if args.no_frames:
                continue
            img = np.asarray(Image.open(fp).convert("RGB"), dtype=np.uint8)
            defect, bad_tiles, total_tiles, region = analyse_frame(img)
            frac = bad_tiles / float(total_tiles)
            frac_samples.append(frac)
            frac_rows.append((region, fr["file"]))
            max_frac = max(max_frac, frac)
            max_region = max(max_region, region)
            if defect:
                note("bad_pixel_%s" % defect)
                bad_ids.add(eid)
                if len(bad_frames) < 200:
                    bad_frames.append([eid, fr["file"], defect,
                                       "%d/%d tiles, region %d"
                                       % (bad_tiles, total_tiles, region)])
                broken = True
        if broken:
            continue

        samples += len(labels)
        by_split[rec["split"]] = by_split.get(rec["split"], 0) + 1
        by_room[rec["room_type"]] = by_room.get(rec["room_type"], 0) + 1
        goal_types[rec["goal_object_type"]] = goal_types.get(rec["goal_object_type"], 0) + 1
        teleports += rec.get("teleports_used", 0)
        for a in labels:
            actions[a] = actions.get(a, 0) + 1
        if rec.get("goal_dist_at_end") is not None:
            end_dists.append(rec["goal_dist_at_end"])

    report = {
        "data": os.path.abspath(args.data),
        "episodes": len(paths),
        "clean_episodes": len(paths) - len(bad_ids),
        "samples": samples,
        "frames": n_frames,
        "issues": issues,
        "by_split": by_split,
        "by_room_type": by_room,
        "goal_types": dict(sorted(goal_types.items(), key=lambda kv: -kv[1])),
        "actions": actions,
        "teleports_total": teleports,
        "bad_tile_frac_max": round(max_frac, 4),
        "largest_bad_region": max_region,
        "bad_tile_frac_mean": (round(statistics.fmean(frac_samples), 4)
                               if frac_samples else None),
        "worst_frames": [[region, path] for region, path in
                         sorted(frac_rows, reverse=True)[:5]],
        "goal_dist_at_end": None if not end_dists else {
            "min": round(min(end_dists), 2),
            "median": round(statistics.median(end_dists), 2),
            "max": round(max(end_dists), 2),
        },
        "bad_frames": bad_frames,
    }

    out = args.report or os.path.join(args.data, "integrity.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    total_actions = sum(actions.values()) or 1
    print("=" * 62)
    print("episodes : %d  (clean %d)" % (report["episodes"], report["clean_episodes"]))
    print("samples  : %d   frames: %d" % (samples, n_frames))
    print("frames   : largest corrupted region %d tiles  bad-tile frac max %.3f  mean %.4f"
          "   (flagged when a contiguous region reaches %d tiles)"
          % (max_region, max_frac, report["bad_tile_frac_mean"] or 0.0,
             simenv.MIN_BAD_REGION))
    if end_dists:
        d = report["goal_dist_at_end"]
        print("goal dist: min %.2f  median %.2f  max %.2f  (success threshold %.1f)"
              % (d["min"], d["median"], d["max"], C.SUCCESS_DIST))
    print("splits   : %s" % json.dumps(by_split))
    print("rooms    : %s" % json.dumps(by_room))
    print("actions  : %s" % ", ".join(
        "%s %.1f%%" % (k, 100.0 * v / total_actions) for k, v in sorted(actions.items())))
    print("goals    : %s" % json.dumps(report["goal_types"]))
    print("issues   : %s" % (json.dumps(issues) if issues else "none"))

    if bad_frames:
        print("\n-- offending frames (first %d) --" % min(len(bad_frames), args.show_bad))
        for row in bad_frames[:args.show_bad]:
            print("   %s  %s  %s  %s" % tuple(row))
    if bad_episodes and not bad_frames:
        print("\n-- offending episodes (first %d) --" % min(len(bad_episodes), args.show_bad))
        for row in bad_episodes[:args.show_bad]:
            print("   %s  %s" % tuple(row))

    print("=" * 62)
    print("report written to %s" % out)
    return 0 if not issues else 2


if __name__ == "__main__":
    sys.exit(main())
