"""Statistics derived from raw navigation episodes, before formatting for SFT."""

from collections import Counter, defaultdict
from statistics import mean, median


def _episode_counts(episodes, field):
    return dict(sorted(Counter(str(ep[field]) for ep in episodes).items()))


def _action_counts(episodes):
    return Counter(action for ep in episodes for action in ep["labels"])


def _describe(episodes, train_majority):
    actions = _action_counts(episodes)
    total = sum(actions.values())
    lengths = [len(ep["labels"]) for ep in episodes]
    scenes = _episode_counts(episodes, "scene")
    repairs = [ep["teleports_used"] for ep in episodes]
    return {
        "episodes": len(episodes),
        "samples": total,
        "frames": sum(len(ep["frames"]) for ep in episodes),
        "scene_count": len(scenes),
        "scenes": list(scenes),
        "episodes_by_scene": scenes,
        "action_counts": dict(sorted(actions.items())),
        "action_fractions": {key: actions[key] / total for key in sorted(actions)},
        "train_majority_baseline": {
            "predicted_action": train_majority,
            "accuracy": actions[train_majority] / total if train_majority and total else None,
        },
        "episodes_by_room": _episode_counts(episodes, "room_type"),
        "episodes_by_goal": _episode_counts(episodes, "goal_object_type"),
        "episodes_by_template": _episode_counts(episodes, "template_id"),
        "episode_length_steps": {
            "min": min(lengths), "median": median(lengths),
            "mean": mean(lengths), "max": max(lengths),
        } if lengths else None,
        "teleport_repairs": sum(repairs),
        "episodes_with_teleport_repairs": sum(n > 0 for n in repairs),
    }


def summarize(episodes):
    """Return overall and per-split counts. Baseline predicts the train majority everywhere."""
    episodes = list(episodes)
    groups = defaultdict(list)
    for episode in episodes:
        groups[episode["split"]].append(episode)
    train_actions = _action_counts(groups.get("train", []))
    train_majority = max(sorted(train_actions), key=train_actions.get, default=None)
    return {
        "overall": _describe(episodes, train_majority),
        "splits": {name: _describe(group, train_majority) for name, group in groups.items()},
    }
