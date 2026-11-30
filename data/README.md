# data_v4 — iTHOR Navigation Dataset (Step 1 Deliverable)

A behaviour-cloning dataset generated automatically inside **AI2-THOR (ai2thor 4.3.0)** across the
120 iTHOR indoor scenes, using a **shortest-path expert** as the teacher.
One *episode* is one complete recording of "walk from the start pose to the goal object"; training
samples are cut from those recordings.

- Episodes: **937**
- Decision samples: **16,384**
- Frames: **16,384** JPEG images, 448×448
- Size on disk: **489 MB**
- Rendering backend: **llvmpipe (pure CPU)**
- Wall-clock generation time: ~30 minutes (four buckets run separately)

> Every number in this document can be recomputed with `navgen/check_dataset.py`.
> Do not hand-edit the statistics.

---

## 1. Dataset size

| split | purpose | episodes | decision samples |
|---|---|---|---|
| train | training | 700 | 12,257 |
| val | hyper-parameter search | 96 | 1,658 |
| test | in-distribution evaluation | 69 | 1,228 |
| heldout | unseen-scene evaluation | 72 | 1,241 |
| **total** | | **937** | **16,384** |

Room types: kitchen 240 / living_room 231 / bedroom 238 / bathroom 228.

---

## 2. Directory layout

```
data_v4/
├── episodes/
│   ├── train/    fp1_00000.json, fp2_00000.json, ...      700 files
│   ├── val/      fp23_00000.json, ...                      96 files
│   ├── test/     fp25_00000.json, ...                      69 files
│   └── heldout/  fp229_00000.json, ...                     72 files
├── frames/
│   ├── fp1_00000/  000.jpg, 001.jpg, ... 023.jpg
│   └── ...                                               937 directories
├── episodes.jsonl        937 lines, one summary per episode (the master index; use this for conversion)
├── integrity.json        integrity report (bad frames, distributions, issue list)
├── stats_train.json      generation statistics (reject reasons, timing, teleport count)
├── stats_val.json
├── stats_test.json
├── stats_heldout.json
├── README.md             this file
└── README_CH.md          Chinese version
```

**Naming rules**

- `episode_id` = `<scene name without the "FloorPlan" prefix>_<5-digit sequence>`, e.g. `fp1_00000`,
  `fp211_00002`. The sequence starts at 0 per scene and is globally unique (verified: no duplicates).
- Frame files live at `frames/<episode_id>/<step:03d>.jpg`, `step` starting at `000`.

---

## 3. Episode JSON structure

```json
{
  "episode_id": "fp1_00000",
  "scene": "FloorPlan1",
  "room_type": "kitchen",
  "split": "train",
  "goal_object_id": "CoffeeMachine_1",
  "goal_object_type": "CoffeeMachine",
  "goal_position": {"x": 2.13, "y": 0.98, "z": -1.24},
  "instruction": "head towards the coffee machine",
  "template_id": 4,
  "start_pose": {"x": 1.25, "y": 0.901, "z": -1.0, "yaw": 0, "horizon": 0},
  "frames": [
    {"step": 0, "file": "frames/fp1_00000/000.jpg",
     "pose": {"x": 1.25, "y": 0.901, "z": -1.0, "yaw": 0.0, "horizon": 0}}
  ],
  "labels": ["RotateRight", "MoveAhead", "MoveAhead", "Done"],
  "num_frames": 21,
  "num_move_actions": 15,
  "teleports_used": 0,
  "success": true,
  "goal_visible_at_end": true,
  "goal_dist_at_end": 0.73
}
```

| field | meaning |
|---|---|
| `instruction` | natural-language goal, built from a template plus the object name |
| `template_id` | which template was used (0–7, see §5.7) |
| `start_pose`, `frames[i].pose` | the pose **actually reported by the simulator**; `yaw` in degrees, `horizon` always 0 |
| `frames` | observation sequence at each decision point; length equals the sample count |
| `labels` | action sequence aligned **one-to-one** with `frames`; the last entry is always `Done` |
| `num_move_actions` | count of `MoveAhead` inside `labels` (rotations excluded) |
| `teleports_used` | how many times a blocked `MoveAhead` had to be repaired with `Teleport` |
| `success` | whether the final state satisfies the success criterion (§5.2) |
| `goal_visible_at_end` | whether the goal is inside the field of view at the end (937/937 true) |
| `goal_dist_at_end` | planar agent-to-goal distance in metres at the end |

### How samples are cut

One episode yields `len(labels)` training samples. Sample `i` is:

```
input : image frames[i]  +  instruction  +  (optional) labels[i-k : i] as action history
target: labels[i]
```

**Action history is not stored in the data file.** It is assembled at training time, on purpose:
this lets the experiments step sweep the history length (k = 0/1/2/4) without regenerating anything.

---

## 4. Integrity

`integrity.json` reports **`issues: {}` — all 937 episodes pass.**

What is checked by `navgen/check_dataset.py`:

1. every frame referenced by a json file exists on disk;
2. `len(frames) == len(labels)` and `labels[-1] == "Done"`;
3. every label is one of `{MoveAhead, RotateLeft, RotateRight, Done}`;
4. every frame carries a complete `pose`;
5. **every frame passes the image-quality check** (guards against corrupted renders, see §5.9);
6. `success` and `goal_visible_at_end` are true.

Re-verify with:

```bash
cd navgen
python check_dataset.py --data ../data_v4
```

This Windows copy has been verified; results match the generation side exactly.

---

## 5. Non-default settings you must know

Everything below is a **manual choice of mine**, differing from AI2-THOR defaults or from the usual
recipe. Changing any of it means **the data has to be regenerated**.

### 5.1 Only four actions, and the horizon is pinned to 0

```
MoveAhead / RotateLeft / RotateRight / Done
```

- **No `LookUp` / `LookDown`.** Camera pitch (`horizon`) is locked to `0` for the whole episode.
- Rationale: if the model is free to pitch the camera during closed-loop evaluation, the evaluation
  viewpoint drifts away from the training distribution and produces undebuggable failures such as
  "the goal is clearly visible but the episode is scored as a failure". Pinning the horizon removes
  that entire class of state mismatch.
- Cost: goals placed high up (top of a cabinet, upper shelf) may fall outside the frame; this is one
  of the reasons episodes get discarded.
- **Adding pitch actions back requires regenerating the whole dataset.**

### 5.2 Success is a geometric distance, not AI2-THOR's visibility flag

```python
success = planar_distance(agent, goal_centre) <= 1.5 metres
```

The AI2-THOR `visible` / `interactable` flags are deliberately not used, because they depend on the
field of view and on rendering details, which makes labels non-reproducible.

**Step 4 must import the same implementation** (`navgen/simenv.py::is_success`), otherwise "expert
success rate" and "model success rate" are not comparable.

### 5.3 Goal objects were filtered by hand

Not every object in a scene can be a goal. The filters, applied in order:

**(a) Blacklist** — these types are never used as goals:

```
structure:            Floor, Wall, Ceiling, Window, WindowFrame, Doorway, Door,
                      FirePlace, StoveKnob
wall-mounted:         Blinds, Curtains, Curtain, ShowerHead, ShowerCurtain, ShowerGlass,
                      ShowerDoor, LightSwitch, LightFixture, CeilingLight, Poster, Painting,
                      PaintingFrame, Mirror, Towel, TowelHolder, HandTowelHolder,
                      ToiletPaper, ToiletPaperHanger, PaperTowelRoll,
                      Faucet, SinkBasin, BathtubBasin
small counter items:  Cup, Mug, Pot, Pan, Plate, Bowl, SoapBar, SoapBottle, SprayBottle,
                      ScrubBrush, DishSponge, Spatula, Knife, Fork, Spoon, Ladle,
                      Apple, Tomato, Egg, Bread, Lettuce, Potato
```

Two reasons for removal:

- **Wall-mounted fittings** (blinds, shower head, towel holder, faucet, sink basin): "walk to the
  blinds" is not a navigation task; they are small, flush with the wall, and frequently out of frame
  at 1.5 m — they were the single largest source of discarded candidates.
- **Small counter items** (cup, pot, plate, a slice of bread): at 448 px and 1.5 m they occupy a few
  dozen pixels, the model cannot recognise them reliably, and the instruction ("go to that cup") is
  not unique anyway.

**(b) Whitelist preferred** — goals are drawn preferentially from furniture and appliances a person
would realistically be told to walk to:

```
Bed, Sofa, ArmChair, Chair, Television, Desk, Dresser, DiningTable, CoffeeTable, SideTable,
Cabinet, Drawer, Shelf, ShelvingUnit, Fridge, Microwave, Sink, Stove, Dishwasher,
CoffeeMachine, Toaster, GarbageCan, Bathtub, Toilet, HousePlant, FloorLamp, DeskLamp,
Safe, CounterTop, Box, Ottoman, Stool
```

If a scene contains no whitelisted object, the generator **falls back** to "everything that survives
the blacklist", so no room type is starved of candidates.

**(c) Unique type** — the object type must occur exactly once in the scene. Two fridges in one
kitchen make "go to the fridge" ambiguous, so such scenes are skipped for that type.

**(d) Start distance ≥ 2.0 m** — otherwise the agent arrives in two steps and the sample carries no
signal.

**(e) Shortest path 4–25 moves** — fewer than 4 is rejected (trivial), more than 25 is rejected
(too long, closed-loop error accumulates).

Outcome: 26 goal types, the most frequent being `Bed` at 7.9%, `Toilet` 7.6%, `Bathtub` 7.6% — a
healthy spread with no single dominant type.

### 5.4 Every episode ends by turning to face the goal

After reaching the nearest reachable grid cell, the agent rotates in place (up to four 90° headings)
until the goal enters the frame, and only then emits `Done`.

- Without this, roughly **64%** of episodes ended with the agent "arrived but facing away", which
  makes the `Done` label unlearnable — the model would have no visual evidence for when to stop.
- If none of the four headings shows the goal, the whole episode is discarded.

Result: the final frame of **937/937** episodes contains the goal. This is the precondition for
training `Done`; please do not break it.

### 5.5 Blocked moves are repaired with Teleport and counted

The expert walks the shortest path on a 0.25 m grid, but `MoveAhead` can fail in narrow doorways
because of the agent's radius. In that case a `Teleport` puts the agent on the intended cell, the
frame is captured as usual (visually identical to a successful move), and `teleports_used` is
incremented.

Total across the dataset: **10 repairs in 937 episodes (1.1%)**. An episode needing more than three
repairs is discarded.

### 5.6 The scene split is my default choice

```
train   : FloorPlan 1-20,   201-220, 301-320, 401-420   (80 plans)
val     : FloorPlan 21-24,  221-224, 321-324, 421-424   (16 plans)
test    : FloorPlan 25-27,  225-227, 325-327, 425-427   (12 plans)
heldout : FloorPlan 28-30,  228-230, 328-330, 428-430   (12 plans)
```

**Split by whole floor plan, never by frame** — otherwise the same scene appears in both training and
test and the resulting scores are meaningless.

This is formally a decision for step 2 / step 5; I applied the community-standard iTHOR split as a
working default. **Changing it requires regenerating the data** (edit `SPLIT_RANGES` in
`navgen/constants.py` and re-run, ~30 minutes).

### 5.7 Instruction templates are split into "train" and "held-out" groups

Eight templates, tagged by `template_id`:

| id | template | used in |
|---|---|---|
| 0 | go to the {obj} | train |
| 1 | navigate to the {obj} | train |
| 2 | walk over to the {obj} | train |
| 3 | make your way to the {obj} | train |
| 4 | head towards the {obj} | train |
| 5 | go to the {obj} and stop | train |
| 6 | your goal is to reach the {obj} | **val / test / heldout only** |
| 7 | please move to the {obj} | **val / test / heldout only** |

So val/test/heldout already contain phrasing the model never saw during training. If accuracy on
`test` is clearly below `val`, the model may simply be memorising sentence patterns — group the
analysis by `template_id` to check this in the experiments step.

### 5.8 Images stored at 448×448, no pre-downscaling

- JPEG quality 92, roughly 33 KB per frame.
- **Native resolution only.** Images can always be downscaled later but never upscaled: going 448 → 224
  is clean, whereas 224 → 336 is interpolation and looks blurry.
- If step 3 runs out of VRAM, downscale **at training time**; do not touch this raw data.

### 5.9 All data was rendered on the CPU, not the GPU

On this machine (WSL2), Mesa's D3D12 backend (GPU rendering) silently produces "half-frame static":
no error, all metadata still valid, per-episode timing unchanged — but the bottom half of the frame
becomes coloured noise. Across three experiments it destroyed two batches of data.

The final dataset is therefore rendered entirely with **llvmpipe (CPU software rasteriser)**. It is
about 5× slower and produced zero failures.

The generator performs a live frame check while capturing: each frame is split into an 8×8 grid and
**if a contiguous region of 8 or more tiles looks like noise, the frame is rejected, the episode is
discarded, and Unity is restarted** — nothing corrupted is ever written to disk.

The threshold was set from these measurements:

| frame | suspicious tiles | largest contiguous region | verdict |
|---|---|---|---|
| flat wall (legal) | 0/64 | 0 | pass |
| stippled ceiling (legal) | 2/64 | 2 | pass |
| half-frame static (corrupt) | 32/64 | 32 | reject |
| full-frame static (corrupt) | 64/64 | 64 | reject |

**If you regenerate data, keep `--backend cpu`.**

---

## 6. Known properties and caveats (pass these on to the team)

### 6.1 Severe class imbalance — open-loop accuracy is uninformative

```
MoveAhead 73.5%   RotateRight 11.1%   RotateLeft 9.6%   Done 5.7%
```

Consequences:

- a model that **always outputs `MoveAhead`** scores **73.5%** open-loop accuracy;
- a model that **never outputs `Done`** scores **94.3%**.

Yet `Done` is the single most important action in a navigation task. Therefore:

- step 3 must report **per-class precision/recall** and a confusion matrix, not just total accuracy;
- step 4 must use **closed-loop success rate** as the primary metric; open-loop accuracy is
  reference only;
- step 5 must quote both numbers above, otherwise a reader will mistake 85% accuracy for
  "the model learned to navigate".

### 6.2 `Done` samples are scarce but grounded

937 episodes contribute only 937 `Done` samples (one per episode). That is inherent to navigation
data, not a defect. §5.4 guarantees that each of those `Done` labels has visual evidence behind it.

### 6.3 The success threshold has a soft boundary

```
goal_dist_at_end : min 0.37   median 0.73   max 1.36   (threshold 1.5)
```

The median of 0.73 m is comfortable, but the **maximum of 1.36 m is only 14 cm from the decision
line**. In closed-loop evaluation a model that stops at 1.6 m is scored as a failure although it is
0.2 m away. Recommend that step 4 additionally report a distance distribution, or dual-threshold
success rates at 1.5 m and 2.0 m, so the conclusion is not hostage to one boundary value.

### 6.4 About 30% of candidate episodes are discarded

Mostly `goal_not_visible` (goal out of frame at the end). This reflects an **environment property**:
roughly a third of iTHOR objects cannot be seen head-on from any reachable cell within 1.5 m, because
they are occluded by furniture or placed too high. It is not a defect in the pipeline.

### 6.5 Four small coverage gaps

- `FloorPlan202`, `FloorPlan417`: **no episodes at all** (78 of the 80 training plans were used).
- `FloorPlan308`: 7 episodes (others mostly 9).
- `FloorPlan425`: only 3 episodes (others 6), which is why `test` has 69 instead of 72 episodes.

This affects under 1% of samples and `test` still covers all 12 of its scenes, so no re-run is
needed. But **do not write "N episodes per scene"** in the report; write "3–9 episodes per scene".

### 6.6 Two fields in `stats_train.json` are wrong

That file is written directly by the generator, and:

```
"episodes": 636      ← wrong, true value is 700
"samples": 11126     ← wrong, true value is 12257
```

Cause: that training run was continued with `--resume` after an interruption. The counter started at
64 and only accumulated the 636 episodes generated in the final invocation. The generator has been
fixed, but this file was not back-filled.

**Use the numbers in §1 of this document, or count directly from `episodes.jsonl`.** The
`reject_reasons`, `seconds` and `teleports` fields in that file are still correct.

### 6.7 Exactly one episode targets a `Desktop`

`Desktop` (the computer tower) is a slightly odd navigation target, but it is a unique standalone
object in that scene and does not affect the overall distribution. It accounts for 1 of 26 goal types.

---

## 7. What each downstream step needs to know

**Step 2 (dataset conversion)**

- Start from `episodes.jsonl` as the master index, then read `episodes/<split>/<id>.json` per episode.
- Import the action vocabulary and prompt template from `navgen/constants.py` — do not write a second
  copy, or the two will drift apart.
- `history` is not in this dataset; assemble it yourself from `labels[:i]` and `frames[i-k:i]`
  according to the training configuration.
- After conversion, run `check_dataset.py` once more to catch path mistakes that silently drop frames.

**Step 3 (training)**

- Only 4 action classes, so the output is very short.
- Remember the class imbalance from §6.1.

**Step 4 (closed-loop evaluation)**

- **Must** import `is_success()` and `teleport()` from `navgen/simenv.py` so the scoring matches the
  data generation exactly.
- Keep `horizon` fixed at 0 during evaluation, otherwise the input distribution differs from training.
- Consider reporting dual-threshold success rates (§6.3).

**Step 5 (experiments)**

- The history-length, data-volume and scene-split ablations need no regeneration — just slice the
  existing 937 episodes.
- For "unseen phrasing" generalisation, group by `template_id` (§5.7).

---

## 8. Reference: generation commands

```bash
cd navgen
source ~/venv-thor/bin/activate

# train
python episode_gen.py --out /home/sky/ece498/data_v4 --scenes train \
    --num 700 --limit-per-scene 9 --seed 0 --backend cpu --restart-every-episodes 0

# val / test / heldout (snapshot stats right after each run)
for spec in "val 96 1" "test 72 2" "heldout 72 3"; do
  set -- $spec
  python episode_gen.py --out /home/sky/ece498/data_v4 --scenes $1 \
      --num $2 --limit-per-scene 6 --seed $3 --backend cpu --restart-every-episodes 0
  cp /home/sky/ece498/data_v4/stats.json /home/sky/ece498/data_v4/stats_$1.json
done
```

Environment: WSL2 Ubuntu 24.04 + Python 3.12 + `ai2thor==4.3.0`
(**do not upgrade to 5.x** — 5.x requires a hardware Vulkan driver, which WSL2 does not provide).
