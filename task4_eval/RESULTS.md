# Task 4 · Closed-loop evaluation results

Owner: Doha. Code: `task4_eval/closed_loop_eval.py` (loop and metrics) and `task4_eval/compare_runs.py`
(tables). Setup and how to reproduce: `task4_eval/README.md`.

## Setup

- **Episodes:** all 72 `heldout` episodes from Task 1 (12 floor plans never seen in training: 3 kitchens,
  3 living rooms, 3 bedrooms, 3 bathrooms; 6 episodes each). Same start pose, goal object and
  instruction as the recorded expert episode.
- **Loop:** current 448×448 view + instruction + last 4 actions → policy → one of
  `MoveAhead / RotateLeft / RotateRight / Done` → AI2-THOR 4.3.0 executes it → repeat until `Done` or
  50 steps (the longest expert path is 39).
- **Success:** the agent **says `Done` by itself** within 1.5 m (planar) of the goal object, using
  Task 1's own `navgen.simenv.is_success`. Reaching the goal without stopping is not a success.
- **Model prompt:** identical to training (Task 2's `user_prompt`, history 4, LLaMA-Factory
  `qwen3_vl_nothink` chat format, checked token-for-token against Task 3's predictions). Greedy
  decoding.
- **Fine-tuned model:** Task 3's `saves/final` LoRA adapter (r=16, lr 1e-4, 2 epochs), merged into
  Qwen3-VL-2B-Instruct.
- **Hardware:** laptop CPU only (Intel, 16 GB RAM, WSL2), float32. About 5 s per model decision,
  0.2 s per simulator step. The untuned run took about 5 h and the fine-tuned run about 4.5 h.
- **Sanity check:** replaying the expert's actions scores 100% with the recorded final distances,
  and our first frame matches Task 1's recorded frame to within 2.7/255 mean pixel difference, so the
  simulator setup matches data generation.

## 1. Main results (72 held-out episodes)

| Policy | Success @1.5 m | Success @2.0 m | Reached goal (oracle) | SPL | Stopped by itself | Median final dist | Mean steps | Blocked moves / ep |
|---|---|---|---|---|---|---|---|---|
| Expert (shortest path) | 100% | 100% | 100% | 1.000 | 100% | 0.72 m | 17.2 | 0.0 |
| Random actions | 0% | 4.2% | 0% | 0.000 | 100% | 2.64 m | 4.3 | 0.2 |
| Always `MoveAhead` | 0% | 0% | 12.5% | 0.000 | 0% | 2.58 m | 50.0 | 45.2 |
| Qwen3-VL-2B, untuned (prompting baseline) | **0%** | 0% | 12.5% | 0.000 | 16.7% | 2.50 m | 42.5 | 37.9 |
| **Qwen3-VL-2B + LoRA (ours)** | **20.8%** | 22.2% | **43.1%** | 0.196 | 30.6% | **1.77 m** | 39.0 | 25.3 |

95% confidence intervals (Wilson): fine-tuned success 13–32%; fine-tuned oracle 32–55%; untuned
success 0–5%. With 72 episodes, differences of a few points are not meaningful, but 0% → 21% is.

No policy produced an invalid reply (every output was exactly one action word).

## 2. Why episodes fail

| Outcome | Untuned | Fine-tuned |
|---|---|---|
| Success | 0 (0%) | 15 (20.8%) |
| Reached the goal but never said `Done` | 9 (12.5%) | 15 (20.8%) |
| Said `Done` in the wrong place | 12 (16.7%) | 7 (9.7%) |
| Stuck against a wall / furniture (≥ half of moves blocked) | 51 (70.8%) | 28 (38.9%) |
| Wandered without reaching the goal | 0 (0%) | 7 (9.7%) |

## 3. Same episodes, untuned vs fine-tuned

The fine-tuned model ended closer to the goal in **44 of 72** episodes, about the same (±5 cm) in 9, and
farther in 19. Median final distance went from 2.50 m to 1.77 m.

| Room type | Episodes | Untuned success | Fine-tuned success | Fine-tuned reached goal |
|---|---|---|---|---|
| Bedroom | 18 | 0 | **7** | 12 |
| Bathroom | 18 | 0 | 5 | 6 |
| Kitchen | 18 | 0 | 2 | 10 |
| Living room | 18 | 0 | 1 | 3 |

## Findings

1. **The untuned model cannot navigate.** It behaves like "always walk forward": 0% success, it
   reaches the goal by accident exactly as often as the `MoveAhead` baseline (12.5%), about 89% of
   its moves hit a wall, and it never turns around. Its single-step accuracy (63.6%, Task 3) hides
   this, because most expert labels are `MoveAhead`.
2. **Fine-tuning teaches real navigation.** Success goes from 0% to 20.8%, and reaching the goal
   rises from 12.5% to 43.1%. Wall bumps drop by a third, and the model ends closer to the goal in 61%
   of episodes. SPL (0.196) is almost equal to the success rate, so successful episodes use
   near-shortest paths, sometimes shorter than the expert's.
3. **Stopping is the main remaining weakness.** The model reaches the goal in 31 episodes but stops
   correctly in only 15. This matches Task 3's offline `Done` recall of 54%, so offline and closed-loop
   evaluation agree. The model is *cautious* rather than random about stopping: when it does say
   `Done`, it is right 15 of 22 times (68%).
4. **Turning is the second weakness.** Even after fine-tuning, about 65% of moves are blocked, i.e.
   it keeps walking into obstacles when it should turn (Task 3's rotation recall was only 33–42%).
5. **Results depend strongly on room type.** Bedrooms are easiest (7/18 successes); living rooms are
   hardest (1/18, reached the goal only 3 times). Living rooms are larger, with longer paths and more
   furniture in the way. Kitchens show the stopping problem most clearly: the goal was reached in 10
   episodes but only 2 stopped correctly.
6. **Single-step accuracy is a poor proxy.** "Always `MoveAhead`" scores 74.5% single-step accuracy
   but 0% closed-loop success. The fine-tuned model's 77.9% accuracy is only +3.4 points above that,
   yet it is the only policy besides the expert that succeeds at all.

## Suggestions for Task 5

- **Stopping:** up-weight or oversample `Done` samples (currently ~6% of training data), or add a
  stopping rule (e.g. say `Done` when the goal object fills enough of the view). Expected gain: up to
  +20 points, since 15 episodes already reach the goal.
- **Turning:** class-balanced loss or more rotation samples; the "stuck against a wall" share
  (39%) measures this directly.
- **Ablations to run with this script:** history length 0/1/2/4 (needs re-training with
  `vln_h0`…`vln_h2` and `--history`), training-data size, adding the EB-Nav samples, and the 1-epoch
  checkpoint (`sw_lr2e-4`) that had lower validation loss.
- **Compute:** each model run takes about 4–5 h on a laptop CPU, but should take about 10–15 min on a
  GPU. Run the ablations on a GPU machine (e.g. one that already has the Task 1 WSL setup).

## Files (paths relative to `task4_eval/`)

| Path | Content |
|---|---|
| `runs/<policy>/summary.json` | averaged metrics, plus breakdowns by room and instruction template |
| `runs/<policy>/episodes.csv` | one row per episode with every metric and the full action list |
| `runs/comparison.md` | the tables above, generated by `compare_runs.py` |
| `videos/` | selected replay videos (see below) |

Selected replays (fine-tuned unless noted):

| Shows | Episode | Instruction |
|---|---|---|
| Clear success | fp329_00000 | please move to the desk lamp |
| Same episode, untuned model | fp329_00000 | please move to the desk lamp |
| Reached the goal but didn't stop | fp229_00003 | please move to the armchair |
| Stopped in the wrong place | fp430_00004 | please move to the counter |
| Stuck against a wall | fp228_00005 | please move to the television |
