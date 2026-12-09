"""Optional step-level diagnostics. Nothing in this logger is sent to the policy."""
from pathlib import Path
import json
from PIL import ImageChops, ImageStat


class Trace:
    def __init__(self, root, ep, image, save_frames=True):
        self.ep = ep
        self.dir = Path(root)/ep["episode_id"]
        self.dir.mkdir(parents=True, exist_ok=True)
        self.save_frames = save_frames
        self.before = self.frame(0, image)
        self.rows = []

    def frame(self, step, image):
        if not self.save_frames and step:
            return None
        name = f"{step:03d}.png"
        image.save(self.dir/name, compress_level=1)
        return name

    def state(self, sim, pose):
        goal = next(o for o in sim.event.metadata["objects"] if o["objectId"] == self.ep["goal_object_id"])
        return dict(pose=pose, distance=sim.goal_dist(), visible=bool(goal.get("visible",False)),
                    goal_position=goal.get("position"))

    def add(self, before, sim, pose, image, new_image, action, raw, ok):
        i = len(self.rows)
        after = self.state(sim, pose)
        diff = ImageStat.Stat(ImageChops.difference(image, new_image)).mean
        frame = self.before if action == "Done" else self.frame(i+1, new_image)
        self.rows.append(dict(episode_id=self.ep["episode_id"], step=i, before=before, after=after,
            frame_before=self.before, frame_after=frame, action=action, raw=raw, executed_ok=ok,
            error=sim.event.metadata.get("errorMessage","") if ok is False else "",
            blocked=action=="MoveAhead" and ok is False, rgb_mae=sum(diff)/len(diff),
            expert_at_same_index=self.ep["labels"][i] if i<len(self.ep["labels"]) else None))
        self.before = frame

    def finish(self):
        tmp = self.dir/"steps.tmp"
        tmp.write_text("".join(json.dumps(r)+"\n" for r in self.rows))
        tmp.replace(self.dir/"steps.jsonl")
