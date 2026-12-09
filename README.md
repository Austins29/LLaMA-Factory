# Embodied VLN Agent via Supervised Fine-Tuning of a Compact VLM

[Task 5 · 停止决策重训：训练样本、启动命令与组员交付要求](task5_experiments/retrain/README.md)

**ECE498eai · Final project** · [Project brief](task.txt) · [Team roles](roles.txt) · [Training results](task3_train/RESULTS.md) · [Closed-loop results](task4_eval/runs/comparison.md) · [Task 5 experiments](task5_experiments/README.md)

Can a compact vision-language model navigate to a requested object and decide when to stop? We train **Qwen3-VL-2B-Instruct** on demonstrations from a shortest-path expert in AI2-THOR. At each decision the model receives a single RGB view, a language goal such as “walk over to the sofa,” and a bounded history of actions. It returns one of four actions.

| Action | Effect |
|---|---|
| `MoveAhead` | Attempt to move forward 0.25 m. An obstacle can block the move. |
| `RotateLeft` / `RotateRight` | Turn 90° in place. |
| `Done` | End the episode. Success requires a planar distance of at most 1.5 m to the specified object. |

The agent has **50 decisions** per episode. Passing within 1.5 m without choosing `Done` does not count as success. Simulator coordinates, distances and visibility flags are available to the teacher and diagnostic tools only.

## Results on unseen scenes

The original experiment used 448 × 448 RGB frames and the last four actions (H4). Offline accuracy measures agreement with the expert on **1,241 recorded decisions**. Closed-loop evaluation starts from **72 episodes in 12 held-out scenes** and lets the policy choose its own route.

| Policy | Offline action accuracy | Reached within 1.5 m | Stopped successfully | Blocked moves per episode | Policy seconds per step¹ |
|---|---:|---:|---:|---:|---:|
| Pretrained Qwen3-VL-2B | 63.6% | 9/72 | 0/72 | 37.9 | 5.68 |
| LoRA fine-tuned Qwen3-VL-2B | **77.9%** | **31/72** | **15/72 (20.8%)** | **25.3** | **4.88** |
| Shortest-path expert | — | 72/72 | 72/72 | 0.0 | — |

¹ CPU inference in the archived Task 4 runs, excluding simulator time. The final LoRA run trained for two epochs with rank 16 and a learning rate of 0.0002. It took 67.8 minutes and peaked at 9,200 MiB of GPU memory. The vision tower and multimodal projector remained frozen.

**Where did the remaining episodes fail?** The adapted model reached the goal in 31 episodes but missed 16 opportunities to finish. It also encountered a blocked move in 51 episodes. These groups overlap. [Task 5](task5_experiments/RESULTS.md) investigates earlier stop labels and recovery demonstrations. The new datasets have been verified. New model scores are pending.

Sources include the [training log](task3_train/results_train.csv), [offline predictions summary](task3_train/results_predict.csv), [pretrained rollouts](task4_eval/runs/base_model/summary.json), [LoRA rollouts](task4_eval/runs/finetuned/summary.json) and [sample videos](task4_eval/videos/).

## Repository map

| Stage | Directory | What to use it for |
|---|---|---|
| 1 · Expert demonstrations | [navgen](navgen/) and [data](data/README.md) | Reproduce the simulator settings, inspect shortest paths and read the original images and trajectories. |
| 2 · Dataset conversion | [task2_vln](task2_vln/README.md) | Build LLaMA-Factory records, construct prompts and verify split isolation. The optional EB-Nav import is separate from the reported expert-only run. |
| 3 · Model adaptation | [task3_train](task3_train/README.md) | Train LoRA adapters, inspect the hyperparameter sweep and evaluate action predictions. The [final adapter](task3_train/saves/final/) is included. |
| 4 · Closed-loop evaluation | [task4_eval](task4_eval/README.md) | Compare the expert, random, forward-only, pretrained and adapted policies in the simulator. |
| 5 · Diagnosis and controlled experiments | [task5_experiments](task5_experiments/README.md) | Reproduce the data audit, build alternative training sets and test collision recovery, course correction and stopping. |

## Data versions

The original collection contains 937 episodes across 120 scenes. Task 5 excludes ten trajectories that used mid-route teleportation, then selects whole training trajectories to fit the course dataset budget. The resulting M0 reference set has 859 episodes across 118 scenes. The 320 × 320 images are downsampled from the original RGB frames.

| Decision samples | Train | Validation | Test | Held-out | Total |
|---|---:|---:|---:|---:|---:|
| Original archive · Tasks 1–4 | 12,257 | 1,658 | 1,228 | 1,241 | 16,384 |
| Task 5 · M0–M3 | 10,984 | 1,658 | 1,117 | 1,241 | 15,000 |
| Task 5 · M4 and its size control | 7,679 | 1,658 | 1,117 | 1,241 | 11,695 |
| Task 5 · M5 and its size control | 7,852 | 1,658 | 1,117 | 1,241 | 11,868 |

Each Task 5 run uses **one** training manifest. The variants share images and evaluation splits. Use validation for model selection and reserve test and held-out scenes for final reporting. Because the archive and M0 differ in both data selection and image size, compare new interventions against M0 under the same settings.

## Quick start

Run the commands below from the repository root with Python 3.12. Reading the archived tables requires no simulator or model download.

### Check or build the Task 5 data

```bash
python -m pip install "Pillow>=10"
python task5_experiments/build_dataset.py --check-only
python task5_experiments/build_dataset.py
```

The first command after installation verifies the manifests, source paths and recovery image hashes. The second builds the shared dataset under `task5_experiments/dataset/` using tracked files only. Allow about 1.5 GB of disk space. See the [Task 5 guide](task5_experiments/README.md) for training and evaluation commands.

### Reproduce the original H4 preprocessing

```bash
git archive --format=zip --prefix=data_v4/ -o ../data_v4.zip HEAD:data
python task2_vln/prepare_dataset.py ../data_v4.zip vln_h4 --history 4
python task2_vln/verify_dataset.py ../data_v4.zip vln_h4 --history 4
```

Use a fresh destination. Follow the [Task 3 training guide](task3_train/README.md) for the Windows PowerShell scripts and LLaMA-Factory environment. The base model is downloaded separately.

### Run a simulator smoke test

On Linux or WSL with a working graphical display, install the pinned simulator dependencies and run a short expert check. AI2-THOR may download its Unity build on first use.

```bash
python -m pip install -r navgen/requirements.txt
python task4_eval/closed_loop_eval.py --policy expert --split val --limit 1 --no-video --out ../vln_expert_smoke
```

The [Task 4 guide](task4_eval/README.md) covers model dependencies and full rollouts. To reproduce the original fine-tuned policy, pass `--policy model --adapter task3_train/saves/final` and keep the original image size and H4 history.

## Remaining experiments

- Compare the Task 5 interventions against the same 320 × 320 prompting and LoRA baselines.
- Vary training data quantity and history length independently, then measure transfer to held-out scenes.
- Report action accuracy, closed-loop success, repeated actions, peak training memory and inference cost together.
