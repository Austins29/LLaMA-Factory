# Task 4 · Closed-loop results (held-out scenes)

## 1. Main results

| Policy | Episodes | Success @1.5 m | Success @2.0 m | Reached goal (oracle) | SPL | Stopped by itself | Median final dist | Mean steps | Blocked moves / ep | L-R flips / ep | s / step |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Expert (shortest path) | 72 | **100.0%** | 100.0% | 100.0% | 1.000 | 100.0% | 0.72 m | 17.2 | 0.0 | 0.01 | 0.12 |
| Random actions | 72 | **0.0%** | 4.2% | 0.0% | 0.000 | 100.0% | 2.64 m | 4.3 | 0.2 | 0.56 | 0.09 |
| Always MoveAhead | 72 | **0.0%** | 0.0% | 12.5% | 0.000 | 0.0% | 2.58 m | 50.0 | 45.2 | 0.00 | 0.07 |
| Qwen3-VL-2B, untuned (prompting) | 72 | **0.0%** | 0.0% | 12.5% | 0.000 | 16.7% | 2.50 m | 42.5 | 37.9 | 0.00 | 5.89 |
| Qwen3-VL-2B + LoRA (ours) | 72 | **20.8%** | 22.2% | 43.1% | 0.196 | 30.6% | 1.77 m | 39.0 | 25.3 | 0.00 | 5.10 |

Success = the agent itself said `Done` within the distance of the goal object (`navgen.simenv.is_success`). Oracle = came within 1.5 m at some point. Episodes are capped at 50 steps; the longest expert path is 39.

## 2. Why episodes fail

| Outcome | Qwen3-VL-2B, untuned (prompting) | Qwen3-VL-2B + LoRA (ours) |
|---|---|---|
| success | 0 (0.0%) | 15 (20.8%) |
| reached the goal but never said Done | 9 (12.5%) | 15 (20.8%) |
| said Done in the wrong place | 12 (16.7%) | 7 (9.7%) |
| stuck against a wall / furniture | 51 (70.8%) | 28 (38.9%) |
| wandered without reaching the goal | 0 (0.0%) | 7 (9.7%) |

## 3. Same episodes, untuned vs fine-tuned

On the 72 episodes both models ran, the fine-tuned model ended **closer** to the goal in 44, about the same (±5 cm) in 9, and farther in 19. Median final distance: 2.50 m → 1.77 m.

| Room | Episodes | Untuned success | Fine-tuned success | Fine-tuned reached goal |
|---|---|---|---|---|
| bathroom | 18 | 0 | 5 | 6 |
| bedroom | 18 | 0 | 7 | 12 |
| kitchen | 18 | 0 | 2 | 10 |
| living_room | 18 | 0 | 1 | 3 |

## 4. Suggested replay videos

| What it shows | Episode | Instruction | Video |
|---|---|---|---|
| Clear success (longest successful path) | fp329_00000 | please move to the desk lamp | `runs/finetuned/videos/fp329_00000_success.mp4` |
| Reached the goal but didn't stop | fp229_00003 | please move to the armchair | `runs/finetuned/videos/fp229_00003_fail.mp4` |
| Stopped in the wrong place | fp430_00004 | please move to the counter | `runs/finetuned/videos/fp430_00004_fail.mp4` |
| Stuck against a wall | fp228_00005 | please move to the television | `runs/finetuned/videos/fp228_00005_fail.mp4` |
| Same episode, untuned model (side-by-side) | fp329_00000 | please move to the desk lamp | `runs/base_model/videos/fp329_00000_fail.mp4` |
