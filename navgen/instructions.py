"""Goal sampling and instruction templates.

Templates 0-5 are used by the train split, 6-7 only by val/test/heldout, so the
language-generalisation column of the report has something to measure. Keep that
split stable: step 5 relies on it.
"""

import constants as C

TEMPLATES = [
    "go to the {obj}",
    "navigate to the {obj}",
    "walk over to the {obj}",
    "make your way to the {obj}",
    "head towards the {obj}",
    "go to the {obj} and stop",
    "your goal is to reach the {obj}",
    "please move to the {obj}",
]

HELDOUT_TEMPLATE_IDS = {6, 7}

# objectType -> surface form. Extend as new goal types appear in stats.
SYNONYMS = {
    "Fridge": "fridge",
    "Microwave": "microwave",
    "Sink": "sink",
    "Toilet": "toilet",
    "Bathtub": "bathtub",
    "Bed": "bed",
    "Sofa": "sofa",
    "Television": "television",
    "CoffeeMachine": "coffee machine",
    "GarbageCan": "garbage can",
    "Dishwasher": "dishwasher",
    "Stove": "stove",
    "Cabinet": "cabinet",
    "Drawer": "drawer",
    "Desk": "desk",
    "Chair": "chair",
    "ArmChair": "armchair",
    "DiningTable": "dining table",
    "SideTable": "side table",
    "CoffeeTable": "coffee table",
    "ShelvingUnit": "shelving unit",
    "BookShelf": "bookshelf",
    "CounterTop": "counter",
    "Towel": "towel",
    "Mirror": "mirror",
    "Lamp": "lamp",
    "Box": "box",
    "Pot": "pot",
}


def surface(obj_type):
    if obj_type in SYNONYMS:
        return SYNONYMS[obj_type]
    # CamelCase -> "camel case", keeps unseen object types readable
    out = []
    for i, ch in enumerate(obj_type):
        if ch.isupper() and i > 0:
            out.append(" ")
        out.append(ch.lower())
    return "".join(out)


def eligible_template_ids(split):
    if split == "train":
        return [i for i in range(len(TEMPLATES)) if i not in HELDOUT_TEMPLATE_IDS]
    return sorted(HELDOUT_TEMPLATE_IDS)


def make_instruction(obj_type, template_id):
    return TEMPLATES[template_id].format(obj=surface(obj_type))


def _blacklisted(obj_type):
    return obj_type in C.BLACKLIST_TYPES


def candidate_goals(objects, start_pose, min_dist=C.MIN_START_GOAL_DIST):
    """Goal objects that are unambiguous (unique type), far enough from the start
    pose to be a real navigation problem, and sensible to be told to walk to.

    Prefers C.GOAL_WHITELIST (furniture / appliances). Falls back to every object
    that survives the blacklist when a room has no whitelisted candidate, so a
    sparse scene degrades instead of producing nothing.
    """
    counts = {}
    for o in objects:
        counts[o["objectType"]] = counts.get(o["objectType"], 0) + 1

    pool = []
    for o in objects:
        t = o["objectType"]
        if _blacklisted(t):
            continue
        if counts[t] != 1:
            continue  # two fridges in one kitchen makes the instruction ambiguous
        if not (o.get("receptacle", False) or not o.get("pickupable", True)):
            continue  # skip small moveable items
        p = o["position"]
        d = ((p["x"] - start_pose["x"]) ** 2 + (p["z"] - start_pose["z"]) ** 2) ** 0.5
        if d < min_dist:
            continue
        pool.append({
            "objectId": o["objectId"],
            "objectType": t,
            "position": p,
            "dist_from_start": round(d, 3),
        })

    preferred = [g for g in pool if g["objectType"] in C.GOAL_WHITELIST]
    out = preferred if preferred else pool
    out.sort(key=lambda x: x["objectId"])
    return out
