# Task 3 · Training (LoRA SFT of Qwen3-VL-2B)

Trains LoRA adapters on `../vln_h4` (12,257 train / 1,658 val decision steps, history 4)
with LLaMA-Factory, logs GPU memory and time for every run, and turns everything into
one results table.

Setup assumed: LLaMA-Factory installed in `%USERPROFILE%\llamafactory\.venv`
(pass `-Venv <path>` to any script otherwise). Run everything in PowerShell from this folder.

## 1. Smoke test (a few minutes)

```powershell
.\run_train.ps1 -Name smoke -Set "max_samples=200","max_steps=20","eval_steps=10"
```

This downloads Qwen3-VL-2B (~4.5 GB) on first use. If the download hangs, run
`$env:HF_ENDPOINT="https://hf-mirror.com"` first. Check `saves\smoke\gpu_mem.csv`
for memory and the log for seconds per step. If you run out of memory, add
`"per_device_train_batch_size=2","gradient_accumulation_steps=8"`.

## 2. Baseline (2 epochs, lr 1e-4, rank 16)

```powershell
.\run_train.ps1 -Name base
```

## 3. Hyperparameter sweep (1 epoch each)

```powershell
.\run_sweep.ps1
```

| run | change from baseline |
|---|---|
| sw_lr5e-5 / sw_lr1e-4 / sw_lr2e-4 | learning rate |
| sw_r8 / sw_r32 | LoRA rank (alpha = 2 × rank) |

Finished runs are skipped, so you can stop and re-run the sweep.

## 4. Action accuracy and inference cost

```powershell
.\predict.ps1 -Run base_model           # pretrained prompting baseline (no adapter)
.\predict.ps1 -Run base                 # fine-tuned, val split
.\predict.ps1 -Run base -Split heldout  # final unseen-scene result
```

Use `-MaxSamples 200` for a quick check. Select models on **val** and touch
**test/heldout** only for the final chosen model.

## 5. Results table

```powershell
python summarize_runs.py
```

Writes `results.md` plus `results_train.csv` / `results_predict.csv`:

- **Training:** lr, rank, epochs, train loss, best and final val loss, minutes,
  samples/s, peak GPU memory, and peak minus idle memory.
- **Prediction:** accuracy, invalid-output rate, per-action recall, ms/sample,
  and peak memory.

Memory comes from `nvidia-smi` sampled every second during the run (`gpu_mem.csv`).
"Peak minus idle" subtracts what was already in use before the run started.
Close other GPU apps (games, browsers with video) during runs.

## Notes for the team

- Always-`MoveAhead` scores 74.5% on heldout, so report per-action recall
  (especially `Done`) alongside accuracy.
- For the history-length ablation, rebuild the data with
  `prepare_dataset.py ... --history 0/2` into `../vln_h0`, `../vln_h2`, then train with
  `-Set "dataset_dir=../vln_h2"`.
- The adapter for closed-loop evaluation is `saves\<run>\` (load it with
  `adapter_name_or_path`, template `qwen3_vl_nothink`).
