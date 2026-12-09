# Task 5 · Navigation experiments

[Task 5 · 停止决策重训：训练样本、启动命令与组员交付要求](retrain/README.md)

[Project overview](../README.md) · [Findings and limitations](RESULTS.md) · [Interactive trajectory report](reports/experiments.html) · [Experiment counts](dataset_improvement/results/variants.csv)

We investigate two questions raised by the original LoRA rollouts. Can an agent recover after a failed move or a wrong turn? Can it learn to stop when the target is close enough? The repository contains the recorded evidence, alternative supervision and training configurations. **Training and closed-loop comparison of the new adapters are pending.**

Download [experiments.html](reports/experiments.html) and open it locally to explore all 627 training trajectories. The page works offline. It plots the live target distance and marks the stop decision under each labeling rule.

## Choose one experiment

| ID | Training examples | Change relative to M0 |
|---|---:|---|
| M0 | 10,984 | Clean expert routes, original endpoints (A) |
| M1 | 10,984 | Substitute 302 decisions after blocked moves |
| M2 | 10,984 | Substitute 879 decisions after deviations |
| M3 | 10,984 | Substitute both sets of corrective decisions |
| M4 | 7,679 | Stop at first entry into the 1.5 m radius (B) |
| M5 | 7,852 | Stop at first entry satisfying both distance and simulator visibility (C) |
| A_match_M4 | 7,679 | Original endpoints, matched to M4 by decision count |
| A_match_M5 | 7,852 | Original endpoints, matched to M5 by decision count |

Each run uses 320 × 320 RGB, a language instruction and up to four previous actions. All eight runs share 1,658 validation, 1,117 test and 1,241 held-out decisions. Each training set covers 78 layouts and 26 target categories. Keep the manifests separate. The two A controls match decision counts, while their episode counts and stop frequencies can differ from B and C.

## Rebuild from a fresh checkout

From the repository root, run the following commands with Python 3.12.

```bash
python -m pip install "Pillow>=10"
python task5_experiments/build_dataset.py --check-only
python task5_experiments/build_dataset.py
```

The builder reads the original [Task 1 archive](../data/), the [selected episodes](dataset_analysis/candidate.jsonl), the [per-run index](dataset_improvement/results/training_index.jsonl.gz) and [295 new images](dataset_improvement/recovery_frames/). It verifies SHA-256 digests for all 11 JSONL manifests and the new images. It exports a LLaMA-Factory dataset under `task5_experiments/dataset/`. The 15,295 shared files include original and alternative observations. Each run uses at most 15,000 decisions across all splits.

The default build does not require a model, GPU, Unity or any external ZIP. It refuses to overwrite an existing output directory. Use `--out` with an unused path for a separate build. The checked-in YAML files expect the default output path.

## Train and predict

Use the same Qwen3-VL-compatible LLaMA-Factory installation as [Task 3](../task3_train/README.md). Run the following from **inside** `task5_experiments/` in an environment with BF16 training support.

```bash
llamafactory-cli train training_configs/M0_train.yaml
llamafactory-cli train training_configs/M0_predict.yaml
```

Replace M0 with any ID above. [Each pair](training_configs/) uses its own output directory under `outputs/`. The training configuration freezes the vision tower and projector, uses rank-16 LoRA and schedules two epochs at a peak learning rate of 0.0002. Prediction uses greedy generation on validation. Record peak GPU memory separately during training, using the same sampling method across runs.

## Evaluate in AI2-THOR

The [evaluation entry point](evaluation/closed_loop.py) reuses the Task 4 simulator, policy classes, action parser and summary metrics. It restricts episode selection to Task 5 IDs, defaults to validation, and resizes the RGB input to 320 × 320 before model inference. Install [Task 1 dependencies](../navgen/requirements.txt) and follow [Task 4 setup](../task4_eval/README.md) for the model and simulator. Run from `task5_experiments/`.

```bash
python evaluation/closed_loop.py --policy expert --split val --limit 1 --trace --no-video --out runs/smoke
python evaluation/closed_loop.py --policy model --split val --history 4 --image-side 320 --trace --no-video --out runs/pretrained_val
python evaluation/closed_loop.py --policy model --adapter outputs/M0 --split val --history 4 --image-side 320 --trace --no-video --out runs/M0_val
```

Run directories contain the configuration, episode logs and aggregate metrics. The trace option also saves step-level observations and feedback. Always use a distinct directory for each policy, split and configuration. Keep the simulator success definition fixed across label variants. Use the validation results to choose configurations before final test and held-out runs.

## Evidence and reproduction

| Directory | Contents |
|---|---|
| [baseline_analysis](baseline_analysis/) | Original dataset audit, repaired-route checks, prediction alignment, fixed-action replay and image sensitivity probes |
| [dataset_analysis](dataset_analysis/) | Selection rules, nested training subsets, room and target coverage, repetition and action distributions |
| [dataset_improvement](dataset_improvement/) | Training replay, physical perturbations, recovery labels, stop rules, variant selection and new frames |
| [evaluation](evaluation/) | Task 5 rollout entry point and optional trace logging |
| [training_configs](training_configs/) | Eight adapter training configurations and eight matching validation prediction configurations |
| [reports](reports/) | Offline report, HTML template and report generator |

For a simulator-free verification, install NumPy and PyYAML alongside Pillow. Run these commands from the repository root.

```bash
python -m pip install "numpy<3" PyYAML
python task5_experiments/verify.py
python task5_experiments/reports/build.py
```

To repeat the original simulator collection, run the following separately from the repository root with AI2-THOR 4.3.0 and a working display. Use fresh scratch directories for independent repeats. This optional path writes separate audit tables and leaves the published training manifests in place.

```bash
python task5_experiments/dataset_improvement/replay_train.py --out ../train_replay
python task5_experiments/dataset_improvement/collect.py --source ../train_replay --out ../recoveries
python task5_experiments/dataset_improvement/supplement.py ../train_replay ../recoveries
python task5_experiments/dataset_improvement/recovery_audit.py ../train_replay ../recoveries --out ../repeat_tables
python task5_experiments/dataset_improvement/diagnostics.py ../train_replay ../recoveries --out ../repeat_tables
python task5_experiments/dataset_improvement/variants.py ../train_replay ../recoveries --out ../repeat_tables
```

Small rendering and physics differences are possible across Unity sessions. The archived [visual review](dataset_improvement/results/render_review.csv) and [source-frame comparison](dataset_improvement/results/rendering.csv) document the decisions used for this snapshot. Use the repository-only builder for exact reproduction of the published inputs.
