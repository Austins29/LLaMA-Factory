# What the original policy misses

[Experiment guide](README.md) · [Trajectory explorer](reports/experiments.html) · [Original closed-loop comparison](../task4_eval/runs/comparison.md)

## Evidence from the baseline

The original LoRA policy predicted 77.9% of held-out expert actions correctly. In closed-loop evaluation it succeeded in 15 of 72 episodes. These measures use different inputs and denominators. The first uses recorded expert views. The second includes the consequences of every action the model chooses.

| Question | Observation | Evidence |
|---|---|---|
| Did the policy get close enough? | 31 episodes reached 1.5 m. Of these, 16 ended without a successful stop. | [Replay summary](baseline_analysis/results/replay.json) |
| Did it stop too early? | 7 of 22 stops failed the distance check. One of those episodes had previously reached the radius. | [Episode records](baseline_analysis/results/replay.csv) |
| Did it get stuck? | 1,821 of 2,509 forward attempts were blocked (72.6%). They account for 64.8% of all 2,810 decisions. | [Task 4 action totals](../task4_eval/runs/finetuned/summary.json) and [step records](baseline_analysis/results/steps.jsonl.gz) |
| What happened after the first collision? | 41 of 51 episodes repeated forward immediately. Of 50 with three subsequent decisions, 8 regained movement within that window. | [Recovery counts](dataset_analysis/rollout.json) |

The [fixed-action replay](baseline_analysis/results/replay.csv) reproduced the main rollout checks within tolerance for 71 of 72 episodes. One distance differed slightly without changing the outcome. Blocked episodes and missed stops overlap. Adding those categories would double-count failures.

## Stop decisions

On the 627 verified training trajectories, only **6** stopped immediately on first entering the radius. In 554 cases the expert continued forward and in 67 it turned. The original labels included 2,466 decisions where the target was already in range and visible but the expert continued moving or turning.

| Label rule | Training rows | Invisible stops | Mean stop distance |
|---|---:|---:|---:|
| A · Original endpoint | 10,984 | 0 | 0.754 m |
| B · First in range | 7,679 | 62 | 1.398 m |
| C · First in range and visible | 7,852 | 0 | 1.391 m |

B and C replace the action at the qualifying decision with `Done` and drop the rest of that demonstration. C retains 173 more decisions than B. The AI2-THOR visibility flag is distance-limited. In a targeted sample of 234 frames just outside the radius, 174 showed the target covering at least 1% of the image. Seeing a target is insufficient evidence of arrival. See [labels](dataset_improvement/results/labels.csv), [room and object breakdowns](dataset_improvement/results/groups.csv) and [instance-mask probes](dataset_improvement/results/probes.csv).

The [fixed-route stop intervention](dataset_improvement/results/historical_ceiling.csv) changes only the stopping time in the original 72 logs. Ground-truth distance would allow 31 successes. Requiring visibility as well would allow 30. These counts describe available opportunities on recorded paths. They do not predict a trained model's success rate. The policy never receives simulator distance or visibility.

## Recovery and course correction

- The original collection contained [ten routes with teleport repairs](baseline_analysis/results/repairs.csv). Task 5 excludes them before selecting complete trajectories. All 8,088 forward moves in the resulting clean training split succeeded.
- On the 78 training layouts, 425 blocked forward attempts yielded 180 verified recovery segments. Another 156 segments correct a skipped turn, wrong turn, early turn or detour. For each segment we executed the corrective route to the original goal. The incorrect actions appear only as history.
- In 65 collision segments the pose, instruction and last four actions stayed unchanged. A single RGB image and bounded action history can therefore leave a collision ambiguous. This test uses metadata and does not establish pixel identity.
- We stop counting new supervision when a segment rejoins a known state. We supplemented underrepresented left turns, excluded a segment with missing wall materials and retained 302 recovery decisions and 879 deviation corrections in M3. Whole clean episodes were removed to keep the training budget fixed.

See the [intervention inventory](dataset_improvement/results/interventions.csv), [ambiguity counts](dataset_improvement/results/ambiguity.json), [retained windows](dataset_improvement/results/windows.csv), [excluded render](dataset_improvement/results/render_review.csv) and [experiment counts](dataset_improvement/results/variants.csv).

## What still needs to be measured

Compare M0 against M4, M5 and the two size controls, then compare M0–M3. Use validation to measure successful stops, premature stops, movement after the first collision and accuracy on unobstructed forward sequences. The [24 old-adapter probes](dataset_improvement/results/old_model_probe.jsonl) use selected training states and cannot establish generalization. The new adapters have no reported results yet.

The course also calls for data-size and action-history ablations. The [nested selection](dataset_analysis/selection.csv) provides 5,492, 8,241 and 10,984 training decisions. Each history-length experiment must use matching prompts in training and evaluation. Report held-out action accuracy, task success, repeated actions, peak training memory and inference time using the same hardware and decoding settings for each comparison.
