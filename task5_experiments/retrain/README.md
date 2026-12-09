# Task 5 training guide: when should the agent stop?

Does labeling the first step where the target is visible and within 1.5 m as `Done` help the agent stop successfully on more held-out routes? The main comparison is `A_match_M5` versus `M5`. Each run starts from the same Qwen3-VL-2B-Instruct base model and trains its own LoRA adapter.

## Get the training data

Sign in with a GitHub account that has access to the repository. Download `Task5_training.zip` and `SHA256SUMS.txt` from the [Task 5 release](https://github.com/Portland-Beast/ECE498eai_final/releases/tag/task5-retrain-v1). Save both files in the same directory.

On Linux, run `sha256sum -c SHA256SUMS.txt`. In PowerShell, run `Get-FileHash Task5_training.zip -Algorithm SHA256` and compare the hash with the value in `SHA256SUMS.txt`. After verifying the download, extract the ZIP and open the `Task5_training` directory containing `task5_experiments` and `task3_train`.

If you already have the full repository, you can run the same commands from the root of the `task5-experiments` branch. The ZIP includes the manifests and images. The repository entry point rebuilds them from the original data if the dataset directory is missing.

## Run training and validation

Activate the single-GPU CUDA environment used for Task 3. It needs a BF16-capable GPU, Pillow, PyTorch, and a LLaMA-Factory installation that supports the `qwen3_vl_nothink` template. The base model must be cached locally or accessible through Hugging Face. On a multi-GPU machine, set `CUDA_VISIBLE_DEVICES` to expose one GPU.

For the default Task 3 environment on Windows, activate it in PowerShell:

```powershell
& "$HOME\llamafactory\.venv\Scripts\Activate.ps1"
```

To check the data without starting training, run:

```sh
python task5_experiments/retrain/run.py check
```

To check the data, train all three adapters, and score each one on the shared validation set, run:

```sh
python task5_experiments/retrain/run.py run
```

The default order is `A_match_M5`, `M5`, then `M0`. If GPU time covers only two runs, prioritize the matched comparison:

```sh
python task5_experiments/retrain/run.py run --models A_match_M5 M5
```

You can run the full-data reference later with `--models M0`.

## What each run measures

Each training decision pairs an RGB image, a language goal, and up to four previous actions with the expert's next action.

| Run | MoveAhead | RotateLeft | RotateRight | Done | Training decisions |
| --- | ---: | ---: | ---: | ---: | ---: |
| A_match_M5 – original endpoints, matched sample count | 5,774 | 755 | 872 | 451 | 7,852 |
| M5 – first visible target within stopping distance | 5,645 | 678 | 902 | 627 | 7,852 |
| M0 – original endpoints, full trajectories | 8,088 | 1,049 | 1,220 | 627 | 10,984 |

M5 ends each trajectory at the first qualifying step and retains all 627 stop labels. A_match_M5 samples the same number of decisions using the original endpoints. The two runs match in size, while their stop-label frequencies and route composition differ. All three use the same 1,658 validation decisions.

The six YAML files in `task5_experiments/training_configs/` specify training and prediction. Training uses 320 × 320 images, up to four previous actions, LoRA rank 16, alpha 32, dropout 0.05, learning rate 2e-4, two epochs, and seed 42. The per-device batch size is 4 with four gradient accumulation steps. The vision tower and multimodal projector stay frozen.

## Return the results

For each run, return the following files under `task5_experiments/`:

| Location | Files to return |
| --- | --- |
| `outputs/<run>/` | `adapter_model.safetensors`, `adapter_config.json`, `train_results.json`, `trainer_state.json` |
| `outputs/<run>/predict_val/` | `generated_predictions.jsonl` and `accuracy.json` |
| `runs/retrain/<run>/` | The entire directory, including logs, elapsed times, software versions, configuration hashes, and GPU memory samples |

GPU memory is sampled once per second across the whole device. When `nvidia-smi` is unavailable, the peak-memory field is empty.

If a run is interrupted, rerun the command for that model. The launcher skips stages that have a completion record and all expected outputs. If it reports an incomplete output directory, save the logs and move the indicated directory aside before retrying. Restarting an incomplete training stage initializes a fresh adapter from the base model.

## Evaluate on the 72 held-out routes

The evaluation teammate needs the full repository, the original scene data, AI2-THOR, and the returned adapters. From `task5_experiments/`, run the following command for each adapter, changing both `--adapter` and `--out` to match the run:

```sh
python evaluation/closed_loop.py --policy model --split heldout --adapter outputs/M5 --out runs/heldout_M5 --image-side 320 --history 4 --max-steps 50 --dtype bfloat16 --no-video
```

Validation accuracy measures agreement with the expert on individual decisions. For closed-loop evaluation, report successful stops across the same 72 starting points. Pair routes by starting point and record successes gained and lost relative to A_match_M5. Also count routes that reach stopping distance, early stops, missed stops after reaching the target, and repeated actions.

## Rebuild the training ZIP

From the full repository root, run:

```sh
python task5_experiments/retrain/package.py Task5_training.zip
```

The ZIP includes one shared copy of the images, the training and validation manifests, the scoring script, and the held-out route IDs. The training and evaluation machines supply the base model weights and simulator, respectively.
