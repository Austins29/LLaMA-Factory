# Task 5 停止决策重训交接

目标是在相同训练预算下，检验把停止标签移到「目标首次进入 1.5 米且可见」的位置，能否提高留出场景的成功停止条数。每条训练记录包含一张 RGB 图、语言目标、最多四步动作历史和一个专家动作。每组都从同一个 Qwen3-VL-2B-Instruct 基座训练独立 LoRA。

## 下载和解压

用具有仓库读取权限的 GitHub 账号打开 [Task 5 训练包发布页](https://github.com/Portland-Beast/ECE498eai_final/releases/tag/task5-retrain-v1)，在 Assets 中下载 `Task5_training.zip` 和 `SHA256SUMS.txt`。两个文件放在同一个目录。在 Linux 上运行 `sha256sum -c SHA256SUMS.txt`，在 PowerShell 中运行 `Get-FileHash Task5_training.zip -Algorithm SHA256` 并与清单核对。校验通过后解压，进入包含 `task5_experiments` 和 `task3_train` 的 `Task5_training` 目录。

如果训练机已检出包含本指南的 `task5-experiments` 分支，也可以直接在仓库根目录执行下方命令。两种入口使用相同的训练配置和样本清单。

## 在训练机执行

使用之前跑通 Task 3 的单卡 BF16 CUDA 环境，先激活它，确认当前环境有 Pillow、PyTorch 和支持 qwen3_vl_nothink 的 LLaMA-Factory。原 Task 3 Windows 默认环境可在 PowerShell 中运行以下命令激活。

```powershell
& "$HOME\llamafactory\.venv\Scripts\Activate.ps1"
```

在完整仓库或解压后的 Task5_training 根目录执行以下命令。首次使用基座需要模型缓存或访问 Hugging Face。解压包已经包含清单和图像，完整仓库会在缺少 dataset 时从仓库内的原始数据重建。训练机有多张卡时，请先设置 CUDA_VISIBLE_DEVICES 只暴露一张卡。

```sh
python task5_experiments/retrain/run.py check
python task5_experiments/retrain/run.py run
```

默认依次训练 A_match_M5、M5、M0，每组自动生成验证预测并评分。若只获批两组 GPU 预算，用下面一条替代第二条命令。以后可用同一个入口加 `--models M0` 单独补全。

```sh
python task5_experiments/retrain/run.py run --models A_match_M5 M5
```

| 训练组 | MoveAhead | RotateLeft | RotateRight | Done | 总决策数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| A_match_M5 · 原终点等量对照 | 5774 | 755 | 872 | 451 | 7852 |
| M5 · 首次达标且可见 | 5645 | 678 | 902 | 627 | 7852 |
| M0 · 全量原终点 | 8088 | 1049 | 1220 | 627 | 10984 |

M5 提前结束轨迹，保留 627 个终点。A_match_M5 照原终点规则抽取等量决策，因此停止样本比例和路线构成仍有差异。三组共享 1,658 条验证决策。固定 320×320、历史最多 4 步、rank 16、alpha 32、dropout 0.05、学习率 2e-4、两轮、种子 42，单卡每批 4、梯度累积 4。视觉塔与多模态投影层冻结。六份原始 YAML 位于 training_configs。

## 交回哪些文件

- 每组交回 task5_experiments/outputs/组名 下的最终 adapter_model.safetensors、adapter_config.json、train_results.json、trainer_state.json，以及 predict_val 内的 generated_predictions.jsonl 和 accuracy.json。
- 同时交回 task5_experiments/runs/retrain/组名。这里记录训练与预测的控制台日志、耗时、软件版本、配置摘要和每秒显存采样。显存是整张卡的占用。没有 nvidia-smi 时显存项为空。
- 脚本会跳过已生成完成记录且产物齐全的阶段。中断后若看到非空输出目录提示，请先保留日志并移走提示的目录，再重新运行对应组。训练阶段会从基座重新开始。
- 评估方收到 adapter 后，在含原始场景数据和 AI2-THOR 的完整仓库中进入 task5_experiments，逐组运行下列命令，将组名同时替换到 adapter 与 out。heldout 使用已冻结的全部 72 个起点。保存路线级结果，按相同起点比较新增成功与丢失成功，同时统计进入范围、过早停止、到达后漏停与重复动作。验证准确率只能回答单步动作是否匹配专家。

```sh
python evaluation/closed_loop.py --policy model --split heldout --adapter outputs/M5 --out runs/heldout_M5 --image-side 320 --history 4 --max-steps 50 --dtype bfloat16 --no-video
```

## 重建交接包

维护者可从完整仓库根目录运行以下命令，生成可直接发给训练同学的 ZIP。三组共用同一份图像，包内包含验证集、评分脚本和留出路线 ID。模拟器与基座权重由各自的运行环境提供。

```sh
python task5_experiments/retrain/package.py Task5_training.zip
```
