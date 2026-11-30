# data_v4 — iTHOR 导航数据集（项目第 1 步产出）

本目录是用 **AI2-THOR (ai2thor 4.3.0)** 在 iTHOR 的 120 个室内场景中，由**最短路径专家**自动演示生成的行为克隆数据集。
每条 episode = 一次完整的"从起点走到目标物"的录制；训练样本由这些录制切分而来。

- 集数：**937**
- 决策样本：**16,384**
- 帧图：**16,384** 张，448×448 JPEG
- 体积：**489 MB**
- 渲染后端：**llvmpipe（纯 CPU）**
- 生成时间：约 30 分钟（四组分别跑）

> 本文件中的每一个数字都可由 `navgen/check_dataset.py` 复算，不要手工编辑统计值。

---

## 1. 数据集规模

| split | 用途 | 集数 | 决策样本 |
|---|---|---|---|
| train | 训练 | 700 | 12,257 |
| val | 调超参 | 96 | 1,658 |
| test | 同分布评测 | 69 | 1,228 |
| heldout | 换场景评测（泛化） | 72 | 1,241 |
| **合计** | | **937** | **16,384** |

房间类型分布：kitchen 240 / living_room 231 / bedroom 238 / bathroom 228。

---

## 2. 目录结构

```
data_v4/
├── episodes/
│   ├── train/    fp1_00000.json, fp2_00000.json, ...      700 个
│   ├── val/      fp23_00000.json, ...                      96 个
│   ├── test/     fp25_00000.json, ...                      69 个
│   └── heldout/  fp229_00000.json, ...                     72 个
├── frames/
│   ├── fp1_00000/  000.jpg, 001.jpg, ... 023.jpg
│   └── ...                                               937 个目录
├── episodes.jsonl        937 行，每行一条 episode 的摘要（总索引，格式转换请用它）
├── integrity.json        完整性审计报告（坏帧、分布、问题清单）
├── stats_train.json      生成时的统计（拒绝原因、耗时、teleport 次数）
├── stats_val.json
├── stats_test.json
├── stats_heldout.json
├── README.md             英文版
└── README_CH.md          中文版（本文件）
```

**命名规则**

- `episode_id` = `<场景名去掉 FloorPlan 前缀>_<5 位序号>`，例如 `fp1_00000`、`fp211_00002`。
  同一场景下序号从 0 连续递增，全库唯一（已校验无重复）。
- 帧文件 `frames/<episode_id>/<step:03d>.jpg`，`step` 从 `000` 开始。

---

## 3. 一条 episode 的 JSON 结构

```json
{
  "episode_id": "fp1_00000",
  "scene": "FloorPlan1",
  "room_type": "kitchen",
  "split": "train",
  "goal_object_id": "CoffeeMachine_1",
  "goal_object_type": "CoffeeMachine",
  "goal_position": {"x": 2.13, "y": 0.98, "z": -1.24},
  "instruction": "head towards the coffee machine",
  "template_id": 4,
  "start_pose": {"x": 1.25, "y": 0.901, "z": -1.0, "yaw": 0, "horizon": 0},
  "frames": [
    {"step": 0, "file": "frames/fp1_00000/000.jpg",
     "pose": {"x": 1.25, "y": 0.901, "z": -1.0, "yaw": 0.0, "horizon": 0}},
    ...
  ],
  "labels": ["RotateRight", "MoveAhead", "...", "Done"],
  "num_frames": 21,
  "num_move_actions": 15,
  "teleports_used": 0,
  "success": true,
  "goal_visible_at_end": true,
  "goal_dist_at_end": 0.73
}
```

| 字段 | 含义 |
|---|---|
| `instruction` | 自然语言目标，由模板 + 物体名生成 |
| `template_id` | 用了哪个模板（0–7，见第 5.7 节） |
| `start_pose` / `frames[i].pose` | 模拟器回报的**真实**位姿，`yaw` 单位度，`horizon` 恒为 0 |
| `frames` | 决策点观测序列，长度 = 样本数 |
| `labels` | 与 `frames` **一一对应**的动作序列，最后一项恒为 `Done` |
| `num_move_actions` | `labels` 中 `MoveAhead` 的个数（不含转向） |
| `teleports_used` | 该 episode 中因碰撞而用 Teleport 修补的次数 |
| `success` | 终点是否满足成功判定（见 5.2） |
| `goal_visible_at_end` | 终点时目标是否在视野内（全库 937/937 为 true） |
| `goal_dist_at_end` | 终点时 agent 与目标的平面距离（米） |

### 样本怎么切分

一条 episode 产生 `len(labels)` 个训练样本，第 `i` 个样本是：

```
输入： frames[i] 这张图  +  instruction  +  （可选）labels[i-k : i] 作为历史动作
输出： labels[i]
```

**历史动作不进数据文件**，只在训练时按需拼接——这是有意的设计，让第 5 步可以自由做 history 长度消融（k=0/1/2/4）而不必重新生成数据。

---

## 4. 数据完整性

`integrity.json` 的结论：**`issues: {}`，937/937 集全部通过。**

校验内容（由 `navgen/check_dataset.py` 执行）：

1. 每个 json 引用的帧文件都存在；
2. `len(frames) == len(labels)`，且 `labels[-1] == "Done"`；
3. 所有标签都在 `{MoveAhead, RotateLeft, RotateRight, Done}` 内；
4. 每一帧都带完整 `pose`；
5. **每一帧都通过图像质量检测**（防止渲染损坏的帧混入，见 5.9）；
6. `success` 与 `goal_visible_at_end` 为 true。

复验命令（在本目录的上一级执行）：

```bash
cd navgen
python check_dataset.py --data ../data_v4
```

Windows 侧已验证过这份拷贝，结果与生成端一致。

---

## 5. ⚠️ 非默认设置清单（最重要的一节）

以下都是**我手动设定的**，与 AI2-THOR 默认行为或通常做法不同。改动任何一项都意味着**数据需要重新生成**。

### 5.1 动作空间只有 4 个，且 horizon 恒为 0

```
MoveAhead / RotateLeft / RotateRight / Done
```

- **没有 `LookUp` / `LookDown`**。摄像机的俯仰角 `horizon` 全程锁定为 `0`。
- 理由：第 4 步做闭环评测时，如果模型能自由抬头低头，评测端的视角就会和生成端不一致，会产生"明明看到目标却判定失败"这类不可调试的 bug。锁死 horizon 消除了一整类状态不一致。
- 代价：目标如果放在高处（柜顶、架子上层），可能不在画面里——这也是部分 episode 被丢弃的原因之一。
- **如果要加回抬低头动作，必须重新生成全部数据。**

### 5.2 成功判定是几何距离，不是 AI2-THOR 的可见性判定

```python
success = 平面距离(agent, 目标物中心) <= 1.5 米
```

没有使用 AI2-THOR 的 `visible` / `interactable` 标志。原因：那样会让标签依赖于视场角和渲染细节，不可复现。

**第 4 步必须 import 同一份实现**（`navgen/simenv.py::is_success`），否则"专家成功率"和"模型成功率"不可比。

### 5.3 目标物体被手动筛选过（你问的那条）

并不是场景里任何物体都能当目标。筛选规则按顺序：

**(a) 黑名单** —— 这些类型永远不会成为目标：

```
结构类：Floor, Wall, Ceiling, Window, WindowFrame, Doorway, Door, FirePlace, StoveKnob
墙面固定件：Blinds, Curtains, Curtain, ShowerHead, ShowerCurtain, ShowerGlass,
           ShowerDoor, LightSwitch, LightFixture, CeilingLight, Poster, Painting,
           PaintingFrame, Mirror, Towel, TowelHolder, HandTowelHolder,
           ToiletPaper, ToiletPaperHanger, PaperTowelRoll,
           Faucet, SinkBasin, BathtubBasin
台面小物件：Cup, Mug, Pot, Pan, Plate, Bowl, SoapBar, SoapBottle, SprayBottle,
           ScrubBrush, DishSponge, Spatula, Knife, Fork, Spoon, Ladle,
           Apple, Tomato, Egg, Bread, Lettuce, Potato
```

移除理由分两类：

- **墙面固定件**（百叶窗、淋浴喷头、毛巾架、水龙头、洗手盆内胆）："走到百叶窗那里"不是导航任务；而且它们贴墙、尺寸小，在 1.5m 处经常不在画面里，是丢弃率的主要来源。
- **台面小物件**（杯子、锅、盘子、一片面包）：在 448 分辨率 + 1.5m 距离下只有几十个像素，模型无法可靠识别，且指令（"走到那个杯子"）不具备唯一性。

**(b) 白名单优先** —— 优先从这些人会真的被指路的家具/家电中选：

```
Bed, Sofa, ArmChair, Chair, Television, Desk, Dresser, DiningTable, CoffeeTable,
SideTable, Cabinet, Drawer, Shelf, ShelvingUnit, Fridge, Microwave, Sink, Stove,
Dishwasher, CoffeeMachine, Toaster, GarbageCan, Bathtub, Toilet, HousePlant,
FloorLamp, DeskLamp, Safe, CounterTop, Box, Ottoman, Stool
```

若某场景里一个白名单物体都没有，则**回退**到"黑名单之外的全部物体"，避免整个场景没有可用目标。

**(c) 类型唯一** —— 该物体类型在同一场景内只能出现一次。场景里有两个冰箱时，指令"去冰箱"有歧义，直接跳过。

**(d) 起始距离 ≥ 2.0 米** —— 否则走两步就到了，样本没有训练价值。

**(e) 最短路径 4–25 步** —— 少于 4 步丢弃（太近、无信息量），超过 25 步丢弃（太长，闭环误差累积过大）。

实际结果：26 种目标类型，最集中的 `Bed` 占 7.9%，`Toilet` 7.6%，`Bathtub` 7.6%——分布是健康的，没有单一类型主导。

### 5.4 每条 episode 结尾会强制"看向目标"

走到最近可达格点后，如果目标不在视野里，agent 会原地转向（最多试 4 个 90° 朝向），直到目标进入画面才输出 `Done`。

- 若不这么做，约 **64%** 的 episode 会在"到了但背对目标"的状态下结束，`Done` 标签就不可学（模型无法从画面判断该不该停）。
- 若 4 个朝向都看不到目标，该 episode 整条丢弃。

结果：**937/937 条 episode 的最后一帧都能看到目标**。这是 `Done` 可训练的前提，请勿破坏。

### 5.5 碰撞用 Teleport 修补，并记录次数

专家走的是 0.25m 网格上的最短路，但 `MoveAhead` 在窄门处可能因 agent 半径碰撞而失败。此时用 `Teleport` 直接把 agent 放到目标格点，帧照常采集（画面连续，与正常移动无异），并在 `teleports_used` 计数。

全库共 **10 次 / 937 条（1.1%）**。若某条 episode 修补超过 3 次则整条丢弃。

### 5.6 场景划分是我定的默认值

```
train   : FloorPlan 1-20,   201-220, 301-320, 401-420   (80 个)
val     : FloorPlan 21-24,  221-224, 321-324, 421-424   (16 个)
test    : FloorPlan 25-27,  225-227, 325-327, 425-427   (12 个)
heldout : FloorPlan 28-30,  228-230, 328-330, 428-430   (12 个)
```

**按整栋房子切分，绝不按帧切分**——否则同一场景会同时出现在训练和测试里，测出来的分数没有意义。

这是第 2 步/第 5 步的决策范围，我按 iTHOR 社区的通行做法先定了。**如果要改，必须在生成之前改**（改 `navgen/constants.py` 的 `SPLIT_RANGES`），改完要重新生成——现在数据已经固化，改划分只能重新跑一遍（约 30 分钟）。

### 5.7 指令模板分成"训练用"和"留出用"两组

8 个模板，用 `template_id` 标记：

| id | 模板 | 使用范围 |
|---|---|---|
| 0 | go to the {obj} | train |
| 1 | navigate to the {obj} | train |
| 2 | walk over to the {obj} | train |
| 3 | make your way to the {obj} | train |
| 4 | head towards the {obj} | train |
| 5 | go to the {obj} and stop | train |
| 6 | your goal is to reach the {obj} | **只用 val/test/heldout** |
| 7 | please move to the {obj} | **只用 val/test/heldout** |

所以 val/test/heldout 里天然包含**训练时没见过的句式**。如果模型在 test 上的动作准确率明显低于 val，可能只是它在背句式——第 5 步做分析时可以用 `template_id` 分组来验证这一点。

### 5.8 图像存 448×448，不预缩放

- JPEG 质量 92，约 33 KB/帧。
- **只存原尺寸，不做下采样**。理由：图只能缩小不能放大。训练要用 224 就从 448 缩，是干净的；反之从 224 放大到 336 只能插值，画面是糊的。
- 若第 3 步显存不够，在**训练时**缩放即可，不要动这份原始数据。

### 5.9 全部数据由 CPU 渲染生成（不是 GPU）

这台机器的 WSL2 上，Mesa 的 D3D12 后端（GPU 渲染）会在**没有任何征兆**的情况下产生"半幅雪花"坏帧——程序不报错、metadata 全部正常、每集耗时也不变，但画面下半幅变成彩色噪声。三次实验里它毁掉了两批数据。

因此最终数据**全部用 llvmpipe（CPU 软件渲染）**生成。代价是慢约 5 倍，收益是零故障。

生成器内置了实时帧检测：每一帧采集时都会做 8×8 分块检查，**如果出现连续 8 块以上的噪声区域，该帧会被拒绝、整条 episode 丢弃、Unity 重启**，绝不落盘。

实测分隔效果（这是阈值设定的依据）：

| 画面 | 疑似噪声块数 | 最大连续区域 | 判定 |
|---|---|---|---|
| 纯色墙（合法） | 0/64 | 0 | 通过 |
| 斑点涂料天花板（合法） | 2/64 | 2 | 通过 |
| 半幅雪花（损坏） | 32/64 | 32 | 拒绝 |
| 全屏雪花（损坏） | 64/64 | 64 | 拒绝 |

**若你要重新生成数据，请务必保持 `--backend cpu`。**

---

## 6. 已知数据特性与瑕疵（交付说明里请一并转达）

### 6.1 类别严重不平衡 —— 开环准确率没有信息量

```
MoveAhead 73.5%   RotateRight 11.1%   RotateLeft 9.6%   Done 5.7%
```

推论：

- 一个**永远输出 `MoveAhead`** 的模型，开环准确率 **73.5%**；
- 一个**永远不输出 `Done`** 的模型，正确率 **94.3%**。

而 `Done` 恰恰是导航任务最核心的动作。所以：

- 第 3 步训练时必须同时看**每类精确率/召回率**和混淆矩阵；
- 第 4 步必须用**闭环成功率**作为主指标，开环准确率只作参考；
- 第 5 步报告里要写明这两行数字，否则读者会把 85% 的准确率误读成"学会了导航"。

### 6.2 `Done` 样本极少但可分

全库 937 条 episode 只贡献 937 个 `Done` 样本（每条最后一个）。这是导航数据的固有性质，不是缺陷。已通过 5.4 的"末尾强制对齐目标"保证这些 `Done` 都是有视觉证据的。

### 6.3 成功阈值附近有边界风险

```
goal_dist_at_end : min 0.37   median 0.73   max 1.36   (阈值 1.5)
```

中位数 0.73m 很宽裕，但**最大 1.36m 离判定线只差 14cm**。闭环评测时，模型停在 1.6m 处就会被判失败，而它其实只差 0.2m。建议第 4 步额外报告一个"距离分布"或"1.5m/2.0m 双阈值成功率"，避免结论被一条边界线左右。

### 6.4 候选 episode 丢弃率约 30%

主要原因是 `goal_not_visible`（终点看不到目标）。这反映的是 iTHOR 的**环境特性**：约三成的物体无法从任何 1.5m 内的可达格点被正面看到（被家具挡住或位置过高）。不是生成流程的缺陷。

### 6.5 场景覆盖有 4 处小缺口

- `FloorPlan202`、`FloorPlan417`：**没有任何产出**（80 个训练场景实际用了 78 个）。
- `FloorPlan308`：只有 7 集（其余多为 9 集）。
- `FloorPlan425`：只有 3 集（其余 6 集），因此 `test` 是 69 集而不是 72 集。

影响不到 1% 的样本量，`test` 仍覆盖全部 12 个场景，无需补跑。但**不要在报告里写"每个场景均生成 N 集"**，应写"每场景 3–9 集"。

### 6.6 `stats_train.json` 的两个字段是错的

该文件由生成器直接写出，其中：

```
"episodes": 636      ← 错，真实是 700
"samples": 11126     ← 错，真实是 12257
```

原因：那次训练运行是**中断后 `--resume` 续跑**的，程序从 64 开始计数，只累加了本次新生成的 636 集。生成器已修复此问题，但这份文件的数值没有回填。

**请使用本文档第 1 节的数字，或直接读 `episodes.jsonl` 统计。** 该文件里的 `reject_reasons`、`seconds`、`teleports` 仍然正确。

### 6.7 只有 1 条 episode 的目标是 `Desktop`

`Desktop`（电脑主机）作为导航目标略奇怪，但它确实是场景里唯一的独立大件，不影响整体。26 种目标类型中它只占 1 条。

---

## 7. 下游各步需要 / 不需要知道的事

**第 2 步（数据集转换）**

- 以 `episodes.jsonl` 为总索引，逐条读 `episodes/<split>/<id>.json`。
- 动作词表与 prompt 模板请 import `navgen/constants.py`，不要另写一份，避免两边漂移。
- `history` 不在这份数据里，需要按训练配置自行拼接（用 `labels[:i]` 和 `frames[i-k:i]`）。
- 转换完成后建议再跑一次 `check_dataset.py`，防止路径写错导致帧丢失。

**第 3 步（训练）**

- 动作类别只有 4 个，输出 token 很短。
- 别忘了 6.1 的类别不平衡。

**第 4 步（闭环评测）**

- **必须** import `navgen/simenv.py` 里的 `is_success()` 和 `teleport()`，与生成本数据时完全一致。
- 评测时 horizon 也要固定为 0，否则和训练分布不一致。
- 建议同时报 1.5m 与 2.0m 双阈值成功率（见 6.3）。

**第 5 步（实验）**

- history 长度、数据量、场景划分三个消融都不需要重新生成数据，直接对现有 937 集做切片即可。
- 若要做"换句式"泛化分析，用 `template_id` 分组（见 5.7）。

---

## 8. 参考：生成命令

```bash
cd navgen
source ~/venv-thor/bin/activate

# train
python episode_gen.py --out /home/sky/ece498/data_v4 --scenes train \
    --num 700 --limit-per-scene 9 --seed 0 --backend cpu --restart-every-episodes 0

# val / test / heldout（每组跑完立刻另存 stats）
for spec in "val 96 1" "test 72 2" "heldout 72 3"; do
  set -- $spec
  python episode_gen.py --out /home/sky/ece498/data_v4 --scenes $1 \
      --num $2 --limit-per-scene 6 --seed $3 --backend cpu --restart-every-episodes 0
  cp /home/sky/ece498/data_v4/stats.json /home/sky/ece498/data_v4/stats_$1.json
done
```

环境：WSL2 Ubuntu 24.04 + Python 3.12 + `ai2thor==4.3.0`（**不要升级到 5.x**，5.x 强制要求硬件 Vulkan，WSL2 没有）。
