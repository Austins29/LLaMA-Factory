"""Data contract for step 1: simulator + expert teacher.

Every downstream step (dataset conversion, LoRA training, closed-loop eval)
imports from this file. Changing a value here invalidates all previously
generated data, so coordinate with the group before editing.
"""

# ---------------------------------------------------------------- action space
# Four discrete actions. Horizon is pinned to 0 for the whole episode, which
# removes a class of state-mismatch bugs between data generation and closed-loop
# evaluation (step 4). If you need LookUp/LookDown later, bump this list and
# re-generate everything.
ACTIONS = ["MoveAhead", "RotateLeft", "RotateRight", "Done"]
ACTION_SET = set(ACTIONS)
MOVE = "MoveAhead"
DONE = "Done"

# ------------------------------------------------------------- simulator config
GRID_SIZE = 0.25          # metres per MoveAhead, also the nav-graph edge length
ROTATE_DEG = 90           # degrees per RotateLeft / RotateRight
HORIZON = 0               # camera pitch, fixed
IMAGE_SIZE = 448          # stored side length (train-time downsampling happens later)
JPEG_QUALITY = 92
VISIBILITY_DIST = 1.5     # ai2thor's own visible/interactable threshold

# --------------------------------------------------------------- episode filters
SUCCESS_DIST = 1.5        # planar agent<->goal distance counted as success
MIN_MOVE_ACTIONS = 4      # shortest-path length bounds, excludes the final Done
MAX_MOVE_ACTIONS = 25
MIN_START_GOAL_DIST = 2.0  # start pose must be at least this far from the goal

# --------------------------------------------------------------- prompt contract
# Kept here for reference; the dataset conversion step (step 2) is what actually
# assembles the message. History length is a training-time knob (step 5 ablation).
PROMPT_TEMPLATE = (
    "You are an indoor navigation agent. Goal: {instruction}\n"
    "Recent actions: {history}\n"
    "Answer with exactly one of: MoveAhead, RotateLeft, RotateRight, Done."
)

# --------------------------------------------------------------- scene metadata
# iTHOR: 30 floor plans per room type.
ROOM_RANGES = {
    "kitchen": (1, 30),
    "living_room": (201, 230),
    "bedroom": (301, 330),
    "bathroom": (401, 430),
}

# Four buckets, split by floor plan. "test" is in-distribution held-out plans,
# "heldout" is the bucket used by the scene-generalisation ablation (step 5).
SPLIT_RANGES = [
    ("train", [(1, 20), (201, 220), (301, 320), (401, 420)]),
    ("val", [(21, 24), (221, 224), (321, 324), (421, 424)]),
    ("test", [(25, 27), (225, 227), (325, 327), (425, 427)]),
    ("heldout", [(28, 30), (228, 230), (328, 330), (428, 430)]),
]

# Objects that must never be a navigation goal.
# Structural geometry, plus wall-mounted fixtures and small countertop items:
# "walk to the blinds" or "walk to the towel holder" is not a navigation task,
# and those targets are also the ones that fail the goal-visible-at-end check
# most often (small, flush with a wall, usually out of frame at eye level).
BLACKLIST_TYPES = {
    # structure
    "Floor", "Wall", "Ceiling", "Window", "WindowFrame", "Doorway", "Door",
    "FirePlace", "StoveKnob",
    # wall-mounted fixtures and fittings
    "Blinds", "Curtains", "Curtain", "ShowerHead", "ShowerCurtain", "ShowerGlass",
    "ShowerDoor", "LightSwitch", "LightFixture", "CeilingLight", "Poster",
    "Painting", "PaintingFrame", "Mirror", "Towel", "TowelHolder",
    "HandTowelHolder", "ToiletPaper", "ToiletPaperHanger", "PaperTowelRoll",
    "Faucet", "SinkBasin", "BathtubBasin",
    # small loose items on counters and tables
    "Cup", "Mug", "Pot", "Pan", "Plate", "Bowl", "SoapBar", "SoapBottle",
    "SprayBottle", "ScrubBrush", "DishSponge", "Spatula", "Knife", "Fork",
    "Spoon", "Ladle", "Apple", "Tomato", "Egg", "Bread", "Lettuce", "Potato",
}

# Preferred navigation targets: furniture and appliances a person would actually
# be told to walk to. If a scene yields none of these, candidate_goals falls back
# to everything that survives the blacklist, so no room type is starved.
GOAL_WHITELIST = {
    "Bed", "Sofa", "ArmChair", "Chair", "Television", "Desk", "Dresser",
    "DiningTable", "CoffeeTable", "SideTable", "Cabinet", "Drawer", "Shelf",
    "ShelvingUnit", "Fridge", "Microwave", "Sink", "Stove", "Dishwasher",
    "CoffeeMachine", "Toaster", "GarbageCan", "Bathtub", "Toilet",
    "HousePlant", "FloorLamp", "DeskLamp", "Safe", "CounterTop", "Box",
    "Ottoman", "Stool",
}


def floor_plan_index(scene):
    """'FloorPlan201' -> 201"""
    return int(scene.replace("FloorPlan", ""))


def room_type(scene):
    idx = floor_plan_index(scene)
    for name, (lo, hi) in ROOM_RANGES.items():
        if lo <= idx <= hi:
            return name
    raise ValueError("unknown floor plan: %s" % scene)


def split_of(scene):
    idx = floor_plan_index(scene)
    for name, ranges in SPLIT_RANGES:
        for lo, hi in ranges:
            if lo <= idx <= hi:
                return name
    raise ValueError("floor plan %s is not in any split" % scene)


def all_scenes(splits=None):
    names = [n for n, _ in SPLIT_RANGES] if splits is None else list(splits)
    out = []
    for n, ranges in SPLIT_RANGES:
        if n not in names:
            continue
        for lo, hi in ranges:
            out.extend("FloorPlan%d" % i for i in range(lo, hi + 1))
    return out
