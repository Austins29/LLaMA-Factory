# Task 2 · 导航决策数据集

本项目将 AI2-THOR 专家轨迹和公开 EB-Nav 轨迹转换为 LLaMA-Factory 多模态训练样本。专家训练集包含 12,257 个决策步，EB-Nav 补充集包含 347 个决策步，合计 12,604 个训练样本。

## 代码入口

| 脚本 | 用途 |
|---|---|
| `prepare_dataset.py` | 读取 Task 1 压缩包，生成各场景切分的 JSONL、图片目录和数据集注册文件 |
| `navigation_prompt.py` | 根据目标指令和最近动作构造模型输入 |
| `summarize.py` | 统计轨迹、场景、动作类别和多数类基线 |
| `fetch_ebnav_images.py` | 从公开图像包按需下载入选动作对应的图像 |
| `import_ebnav.py` | 匹配场景、筛选动作、合并重复样本并注册 EB-Nav 补充集 |
| `verify_dataset.py`、`verify_ebnav.py` | 核对样本、图像、标签、历史动作和场景切分 |

源码包包含上述脚本和本说明。使用源码重建数据的命令见「复现和检查」。使用完整数据包时，可直接加载已生成的数据。

## LLaMA-Factory 数据配置

将 `dataset_dir` 设为包含 `dataset_info.json` 的目录。以下配置使用专家训练集与按场景划分的验证集。

```yaml
dataset_dir: /path/to/task2_vln
dataset: vln_train
eval_dataset: vln_val
template: qwen3_vl_nothink
eval_strategy: epoch
per_device_eval_batch_size: 1
```

联合使用公开数据时，将 `dataset` 设为 `vln_train,vln_ebnav_train`。`vln_test` 与 `vln_heldout` 用于模型选定后的评测。图像路径相对于 `dataset_dir`，如显式配置 `media_dir`，也应指向该目录。使用预划分验证集时，保留默认的 `val_size: 0`。加载全量数据时，移除示例配置中的 `max_samples: 1000`。[多模态数据格式](https://github.com/hiyouga/LLaMA-Factory/blob/main/data/README.md) · [Qwen3-VL 配置示例](https://github.com/hiyouga/LLaMA-Factory/blob/main/examples/train_lora/qwen3vl_lora_sft.yaml)

## 团队样本如何构造

数据来自团队 Task 1 在 AI2-THOR 4.3.0 中生成的最短路径专家示范。每个决策步对应一张 448 × 448 RGB 图像。模型看到当前帧、目标指令，以及同一条轨迹内最近最多 4 个先前动作，按从旧到新的顺序排列。第一步的历史写作 `none`。第 t 行的答案取自同一步的专家标签。位姿、物体坐标和成功标记仅供分析与回放。

下面是训练集的第一条真实记录。训练文件中每条记录占一行。

```json
{
  "messages": [
    {
      "role": "user",
      "content": "<image>\nGoal: navigate to the television\nRecent actions (oldest first): none\nChoose exactly one action: MoveAhead, RotateLeft, RotateRight, Done. Reply with the action only."
    },
    {"role": "assistant", "content": "MoveAhead"}
  ],
  "images": ["frames/fp207_00000/000.jpg"]
}
```

## 团队专家数据统计

下表按实际轨迹重新计算。各集合的场景两两互斥，每条轨迹完整保留。

| 集合 | 实际场景 | 轨迹 | 决策步 | MoveAhead | RotateLeft | RotateRight | Done |
|---|---:|---:|---:|---:|---:|---:|---:|
| train | 78 | 700 | 12,257 | 9,036 | 1,169 | 1,352 | 700 |
| val | 16 | 96 | 1,658 | 1,210 | 156 | 196 | 96 |
| test | 12 | 69 | 1,228 | 880 | 136 | 143 | 69 |
| heldout | 12 | 72 | 1,241 | 924 | 115 | 130 | 72 |
| **总计** | **118** | **937** | **16,384** | **12,050** | **1,576** | **1,821** | **937** |

- **规模。** 训练部分有 12,257 个决策步，在项目给出的约 5,000–15,000 范围内。含评测的总数比 15,000 多 1,384 步，本次保留全部原始轨迹。训练实际覆盖 78 个场景，预留的 FloorPlan202 和 FloorPlan417 没有入选轨迹。
- **类别比例。** 在 heldout 上恒猜 `MoveAhead` 可答对 924 / 1,241 步（74.46%），但会错过全部 72 个 `Done`。对齐实验结果时，可同时看每类召回率和闭环成功率。这里的 74.46% 是常数策略的离线准确率。
- **泛化范围。** 训练指令来自模板 0–5，val、test 和 heldout 使用模板 6–7。分数反映对新场景和新措辞的联合泛化，单靠这些切分无法分离两者的作用。
- **轨迹来源。** 团队数据中有 10 次专家移动通过传送修复，train 和 test 各 5 次。完整房间、目标类别、指令模板、场景及轨迹长度统计见 `statistics.json`。统计值直接来自原始轨迹；原包的 `stats_train.json` 有断点续跑造成的少计。

## 轨迹索引与闭环评测接口

`episode_manifest.jsonl` 每行一条轨迹，包含 split、scene、episode_id、start_pose、目标物体 ID 和坐标。选取 `split == "heldout"` 可得到 72 个最终评测起点。同一步的图像路径可还原轨迹 ID 和步号。基线与微调模型均可复用 `navigation_prompt.user_prompt(instruction, past_actions, history=4)`；在闭环中传入本轮实际动作历史，每次重置 episode 时清空历史。模型每步从当前模拟器视图重新决策。

Task 1 使用 0.25 m 前进、90° 转向和固定水平视角。专家到达后转向目标再标记 `Done`。按数据生成时使用的距离定义，终止位置与目标中心在水平面相距至多 1.5 m 算到达。

## 公开 EB-Nav 导入结果

使用 EmbodiedBench 公开的多步模型轨迹，并根据官方 base 任务表中的场景和指令匹配团队切分。EB-Nav 记录的是模型尝试，动作执行成功只表示模拟器接受了这一步。它与团队最短路径专家的示范质量有区别。[固定版本的公开数据集](https://huggingface.co/datasets/EmbodiedBench/EB-Nav_trajectory_dataset/tree/c8e0ed66aa62432267ba19f59d87fe9724c18f45) · [官方 base 场景表](https://github.com/EmbodiedBench/EmbodiedBench/blob/9be4e980e9cd6bcb38373cd4aab7c32724bdd401/embodiedbench/envs/eb_navigation/datasets/base.json)

| 筛选阶段 | 数量 |
|---|---:|
| 上游全部多步轨迹 | 3,300 条 |
| base 子集 | 660 条 |
| 落在团队训练场景内 | 330 条 |
| 成功完成任务，已导入完整动作记录 | 153 条轨迹，1,896 步 |
| 当前动作与历史均符合训练条件 | 355 步 |
| 合并 8 个完全重复输入与标签后 | **347 个训练样本，344 张不同图像，27 个场景** |

- **图像与动作。** 每个计划的首个动作配上游 `input_image_path`。计划内后续动作配前一步产生的 `img_path`。逐一检查步号连续以及图像路径中的步号。包内含这 347 个样本用到的全部原始 500 × 500 PNG。
- **筛选规则。** 当前视线水平，当前动作及最近最多四个实际动作都必须执行成功且属于前进、左转或右转。每个候选样本的目标指令、历史和标签都可回溯到轨迹。根据解码像素、目标文本和实际历史识别重复输入，有标签冲突的整组剔除；本次无此类冲突。
- **标签分布。** `MoveAhead` 293，`RotateRight` 48，`RotateLeft` 6，`Done` 0。EB-Nav 环境会在满足条件时结束，没有可直接导入的主动停止动作。本项目的停止监督来自团队专家。验证、测试与最终留出场景均未用于公开补充集。[官方动作和终止规则](https://github.com/EmbodiedBench/EmbodiedBench/blob/9be4e980e9cd6bcb38373cd4aab7c32724bdd401/embodiedbench/envs/eb_navigation/EBNavEnv.py)
- **文件。** `ebnav/train.jsonl` 和 `ebnav/images/` 可直接用于训练。`ebnav/trajectories.jsonl` 保留 153 条轨迹的完整动作序列、上游图像路径、起点和目标。`ebnav/decision_index.jsonl` 记录候选样本来自哪个模型、哪个任务、第几步及其去重结果，`training_row` 从 1 计数。完整数量和来源版本见 `ebnav/statistics.json`。

## 复现和检查

在脚本所在目录运行下列命令，可从原始压缩包重新导出数据。第一个命令只用 Python 标准库，校验脚本额外依赖 Pillow。输出路径须指向新目录。

```bash
python prepare_dataset.py /path/to/data_v4.zip ../task2_h2 --history 2
python -m pip install Pillow
python verify_dataset.py /path/to/data_v4.zip ../task2_h2 --history 2
```

将历史长度设为 0、1、2 或 4，可在同一批图像、标签和场景切分上比较历史信息的影响。检查当前交付可直接执行 `python verify_dataset.py /path/to/data_v4.zip . --history 4`。脚本逐条核对分区、消息、标签和历史，逐张比对原始 JPEG 字节并解码。原始 ZIP 的 SHA-256 记录在 `statistics.json`。

**检查已交付的 EB-Nav 补充集。** 在本目录运行 `python verify_ebnav.py .`。该命令离线复核原始动作记录与训练行的对应、图片哈希、去重、统计和场景隔离。

**从上游重建完整交付的数据。** 准备固定版本的 [多步轨迹 JSON](https://huggingface.co/datasets/EmbodiedBench/EB-Nav_trajectory_dataset/resolve/c8e0ed66aa62432267ba19f59d87fe9724c18f45/eb-nav_dataset_multi_step.json) 和 [base.json](https://raw.githubusercontent.com/EmbodiedBench/EmbodiedBench/9be4e980e9cd6bcb38373cd4aab7c32724bdd401/embodiedbench/envs/eb_navigation/datasets/base.json)。以下命令创建新目录，使用历史长度 4。抓图脚本使用 curl 按需读取官方图片 ZIP，并核验中央目录及各图像 CRC。已有官方完整 images.zip 时，可以用它代替 selected_images.zip 并跳过抓图命令。

```bash
python prepare_dataset.py /path/to/data_v4.zip ../task2_rebuilt --history 4
python fetch_ebnav_images.py eb-nav_dataset_multi_step.json base.json ../task2_rebuilt/episode_manifest.jsonl ./range_cache ./selected_images.zip
python import_ebnav.py eb-nav_dataset_multi_step.json base.json ./selected_images.zip ../task2_rebuilt/episode_manifest.jsonl ../task2_rebuilt/ebnav --register
python verify_ebnav.py ../task2_rebuilt
```
