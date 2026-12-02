# Task 4 · Closed-loop evaluation

Owner: Doha (role 4). The model drives the agent by itself in AI2-THOR, on scenes it never saw in
training, and we measure whether it actually reaches the goal.

```
current view + instruction + last 4 actions  ->  policy  ->  action  ->  simulator  ->  new view  -> ...
```

The loop stops when the policy says `Done` or after `--max-steps` (default 50; the longest expert
episode is 39 steps).

## What gets measured (per episode, and averaged in `summary.json`)

| metric | meaning |
|---|---|
| `success_1.5m` | agent **stopped by itself** within 1.5 m of the goal, using `navgen.simenv.is_success` — **main result** |
| `success_2.0m` | same at 2.0 m (soft boundary check, data README §6.3) |
| `oracle_success_1.5m` | got within 1.5 m at some point, even if it didn't stop there |
| `spl_1.5m` | success weighted by path efficiency (expert moves / agent moves) |
| `final_dist`, `min_dist` | distance to goal at the end / closest it got |
| `timeouts` | never said `Done` |
| `left_right_flips`, `full_spins`, `revisited_states` | repeated-action / dithering / looping behaviour |
| `blocked_moves` | `MoveAhead` into a wall or furniture |
| `invalid_outputs` | replies that weren't exactly one action word |
| `policy_s_per_step`, `sim_s_per_step` | inference cost and simulator cost |
| by room type, by instruction template | breakdowns for Task 5 |

`start_frame_diff` compares our first view with Siyuan's recorded first frame. It should be small
(roughly under 10 out of 255, JPEG noise). If it is large, the camera or scene settings differ from data
generation — stop and check with Siyuan before trusting any numbers.

## Policies we compare

| `--policy` | what it is | why |
|---|---|---|
| `expert` | replays the recorded expert actions | sanity check of the simulator setup: must be ~100% |
| `random` | random action each step | lower bound |
| `forward` | always `MoveAhead` | the "dumb" baseline from the class-imbalance warning |
| `model` | untuned Qwen3-VL-2B | prompting baseline |
| `model --adapter ...` | Austin's fine-tuned LoRA | **our model** |

## Setup on a Windows laptop (CPU only, no NVIDIA GPU needed)

AI2-THOR 4.3.0 runs on Linux, so everything runs inside WSL2, exactly like Siyuan's data generation.

1. **Install WSL2 Ubuntu** (PowerShell as admin): `wsl --install -d Ubuntu-24.04`, then reboot.
2. **Give WSL enough memory.** By default it only gets half your RAM, which is too little for the
   model plus the simulator. Create `C:\Users\<you>\.wslconfig`:
   ```ini
   [wsl2]
   memory=12GB
   swap=8GB
   ```
   then `wsl --shutdown` in PowerShell and reopen Ubuntu.
3. **Inside Ubuntu.** Siyuan used Ubuntu 24.04 + Python 3.12. On Ubuntu 20.04 (Python 3.8 is too old
   for the model libraries) get Python 3.12 through Miniconda instead:
   ```bash
   sudo apt update && sudo apt install -y git ffmpeg mesa-utils libgl1-mesa-dri
   # Python 3.12 (20.04 only; on 24.04 you can use python3 -m venv instead)
   wget https://mirrors.tuna.tsinghua.edu.cn/anaconda/miniconda/Miniconda3-latest-Linux-x86_64.sh
   bash Miniconda3-latest-Linux-x86_64.sh        # accept the licence, answer yes to init, reopen Ubuntu
   conda create -n eval python=3.12 -y && conda activate eval

   git clone https://github.com/Portland-Beast/ECE498eai_final ~/ECE498eai_final   # keep it in ~, not /mnt/c (much faster)
   cd ~/ECE498eai_final
   pip install -r navgen/requirements.txt               # ai2thor==4.3.0 - NOT 5.x
   pip install torch --index-url https://download.pytorch.org/whl/cpu
   pip install "transformers>=4.57" peft accelerate
   export HF_ENDPOINT=https://hf-mirror.com            # if Hugging Face downloads hang
   ```
   The first simulator start downloads Unity (~1 GB) and can take a couple of minutes. If AI2-THOR
   fails to start, ask Siyuan for his exact WSL setup (he ran the same version on CPU).
4. **Get Austin's adapter** (~70 MB) and put it in `adapters/final/` (the folder with
   `adapter_config.json` and `adapter_model.safetensors`).

The script imports Siyuan's `navgen/` directly: same Controller settings, same `teleport()`, same
`is_success()` (planar distance to the goal object's live position) and the same corrupted-frame
detector as data generation, so our numbers are directly comparable with the expert's.

## Run order

Run from the repo root inside WSL. Every run can be stopped and restarted — finished episodes are skipped.

```bash
# 1. Simulator sanity check (minutes). Expect success 100% and small start_frame_diff.
python task4_eval/closed_loop_eval.py --policy expert --out runs/expert

# 2. Cheap baselines (minutes)
python task4_eval/closed_loop_eval.py --policy random  --out runs/random
python task4_eval/closed_loop_eval.py --policy forward --out runs/forward

# 3. Time the model first: 2 episodes, then read policy_s_per_step
python task4_eval/closed_loop_eval.py --policy model --limit 2 --out runs/_timing

# 4. Full runs — leave overnight, laptop plugged in, sleep disabled
python task4_eval/closed_loop_eval.py --policy model --out runs/base_model
python task4_eval/closed_loop_eval.py --policy model --adapter adapters/final --out runs/finetuned
```

If you run out of memory, add `--dtype bfloat16` (about 5 GB instead of 9 GB, but often slower on
laptop CPUs). Speed estimate: 72 held-out episodes × about 17–25 steps is about 1,500 model calls, so
at a few seconds each a full run takes a few hours. Step 3 tells you the real number.

## Outputs (per run folder)

- `episodes.jsonl` / `episodes.csv` — one row per episode with every metric and the full action list (**hand this to Task 5**)
- `summary.json` — averaged metrics plus breakdowns by room and instruction template
- `videos/<episode>_success.mp4` / `_fail.mp4` — replay with the instruction, each action and the final verdict
- `config.json` — exact settings used

Rebuild the summary at any time: `python task4_eval/closed_loop_eval.py --summarize runs/finetuned`

## Settings that must match training / data generation

- Prompt: built with `task2_vln/navigation_prompt.user_prompt(..., history=4)` and the same chat
  format LLaMA-Factory used (checked token-for-token against Austin's `generated_predictions.jsonl`).
- Greedy decoding, `max_new_tokens=8`, 448×448 frames.
- Actions: `MoveAhead` 0.25 m, 90° rotations, camera horizon fixed at 0, no LookUp/LookDown.
- Same start pose and goal as the recorded expert episode (`data/episodes/heldout/*.json`).
- An unrecognisable reply is counted as invalid and executed as `MoveAhead`.

## Tested so far

Tested against a fake grid simulator with Siyuan's `navgen` code: replaying the expert actions
reproduces all 16,384 recorded poses exactly, scores 100%, and every final distance matches the
recorded `goal_dist_at_end` exactly. The prompt matches training token-for-token. Not yet run against
real AI2-THOR or the real model; step 1 of the run order is that check.
