# Task 3 · Training results (LoRA SFT of Qwen3-VL-2B)

Owner: Austin (role 3, training). Hardware: NVIDIA GeForce RTX 5070 Ti Laptop GPU, 12 GB, Windows.
All numbers come from `results.md` / `results_*.csv` in this folder, produced by
`summarize_runs.py` from the logs of each run.

## Setup

| | |
|---|---|
| Base model | Qwen/Qwen3-VL-2B-Instruct |
| Method | LoRA on all language-model linear layers; vision tower and projector frozen |
| Data | `vln_h4`: 12,257 train / 1,658 val / 1,241 heldout decision steps, 448×448 frame, history of last 4 actions |
| Template | `qwen3_vl_nothink`; loss on the action only (image and prompt masked) |
| Batch | 4 per step × 4 accumulation = 16 effective; bf16, cosine schedule, 5% warmup |
| Framework | LLaMA-Factory, `configs/train_base.yaml` |

## Hyperparameter sweep (1 epoch each, change one thing from lr 1e-4 / rank 16)

| Run | LR | LoRA rank | Val loss | Peak GPU mem | Training mem (peak − idle) | Time |
|---|---|---|---|---|---|---|
| sw_lr5e-5 | 5e-5 | 16 | 0.146 | 9.0 GB | 6.9 GB | 36 min |
| sw_lr1e-4 | 1e-4 | 16 | 0.138 | 9.0 GB | 6.9 GB | 35 min |
| **sw_lr2e-4** | **2e-4** | **16** | **0.133** | 9.1 GB | 6.9 GB | 36 min |
| sw_r8 | 1e-4 | 8 | 0.142 | 8.9 GB | 6.8 GB | 35 min |
| sw_r32 | 1e-4 | 32 | 0.133 | 9.4 GB | 7.2 GB | 35 min |

- Higher learning rate and higher rank both help slightly. lr 2e-4 at rank 16 matches rank 32 without the extra memory, so it was chosen.
- Memory depends on LoRA rank (more adapter parameters), not on learning rate. Throughput was ~6.2 samples/s in every run.
- GB here means GiB (MiB / 1024). Memory is sampled from `nvidia-smi` once per second; "peak − idle" subtracts what was already on the GPU before the run started.

## Final model

`final`: lr 2e-4, rank 16, 2 epochs, 68 min, peak 9.0 GB (6.9 GB for training).
Adapter: `saves/final/` (not in git; ~70 MB, shared separately).

## Offline action accuracy

Greedy decoding, one action per step, compared with the expert label.

| Model | Split | Accuracy | MoveAhead | RotateLeft | RotateRight | Done |
|---|---|---|---|---|---|---|
| Untuned Qwen3-VL-2B (prompting baseline) | val | 60.3% | 81.6% | 2.6% | 0.0% | 9.4% |
| Fine-tuned (`final`) | val | **77.8%** | 89.3% | 38.5% | 44.9% | 63.5% |
| Untuned Qwen3-VL-2B (prompting baseline) | heldout | 63.6% | 84.2% | 4.3% | 0.0% | 8.3% |
| Fine-tuned (`final`) | heldout | **77.9%** | 90.5% | 33.0% | 41.5% | 54.2% |

Per-action columns are recall. Invalid (non-action) outputs: 0% for both models.

Reference: always answering `MoveAhead` scores 74.5% on heldout (73.0% on val) but never turns or stops.

**Takeaways**
- The untuned model is worse than the constant `MoveAhead` policy: it almost never turns and says `Done` at the wrong time (157 predicted vs 72 true on heldout).
- Fine-tuning gives +14 points of accuracy on unseen scenes, and the main gain is in the actions that matter for closed-loop success: turning recall goes from ~0–4% to 33–42%, and `Done` recall from 8% to 54%.
- Turning is still the weakest skill, so missed goals in closed-loop evaluation are expected mostly from late or missing turns.
- Validation and heldout results are almost the same, so the model generalises to new scenes (and new instruction wording) about as well as to the validation scenes.

## Inference cost (offline, batch 8, bf16)

| Model | Split | ms / decision | Peak GPU mem | Model mem (peak − idle) |
|---|---|---|---|---|
| Untuned | val / heldout | 107 / 91 | 7.1 / 6.8 GB | 4.7 / 4.6 GB |
| Fine-tuned | val / heldout | 86 / 114 | 7.1 / 7.1 GB | 4.8 / 4.7 GB |

The time includes model loading, so the cost per decision in a long closed-loop run will be somewhat lower. The LoRA adapter adds almost nothing to memory.

## Open check

The 2-epoch `final` ended with a slightly higher val loss (0.143) than the 1-epoch `sw_lr2e-4` (0.133), so the second epoch may overfit slightly. Run `.\predict.ps1 -Run sw_lr2e-4` and compare val accuracy and `Done` recall; if it is as good or better, use `sw_lr2e-4` as the model for closed-loop evaluation.

## For the closed-loop evaluation (role 4)

- Base model `Qwen/Qwen3-VL-2B-Instruct` + adapter `saves/final/`, template `qwen3_vl_nothink`, `image_max_pixels: 200704`.
- Build each prompt with `task2_vln/navigation_prompt.user_prompt(instruction, past_actions, history=4)` so it matches training.
- Greedy decoding, `max_new_tokens: 8`; the reply is a single action word.

## Reproduce

See `README.md`. In short: `run_train.ps1` (one run), `run_sweep.ps1` (sweep),
`predict.ps1` (accuracy + inference cost), `summarize_runs.py` (tables).
The smoke-test row in `results.md` (200 samples) is only a pipeline check and is not part of these results.
