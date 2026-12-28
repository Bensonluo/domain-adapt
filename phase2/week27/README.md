# Week 27：蒸馏方法对照实验

> 目标：在相同学生、任务和评测上，比较不同监督信号与轨迹刷新方式。
> 状态：完成五种监督方式、筛选纠错与九组轨迹刷新对照

### Day 1–2

实验 1 以同一 SFT 检查点为起点，比较继续 SFT、固定数据 Logit KD、筛选式 SFT、选项反向 KL 与 GRPO。记录候选数、筛选回退和各自的训练预算。

### Day 3–4

实验 2 固定教师和逐 token 损失，分别使用初始学生轨迹、定期刷新、每次更新后刷新。记录有效 token 与轨迹版本。

### Day 5

按题配对比较正负变化，列出区间与种子间波动。区分等决策次数和等在线训练时间下的结果。

## 任务清单

- [x] w27-1 实验 1 对比监督方式
- [x] w27-2 实验 2 对比轨迹刷新频率
- [x] w27-3 复核逐题差异与训练预算

## 实验记录与复测

**实验 1** 从 109/195 的 SFT 适配器出发，沿用 32 道训练题，每题只学一个选项位置。选项空间归一化为 A–E。固定教师分布用正向 KL，在线重算分布用解析反向 KL。第一个选项之前没有学生自己生成的前缀，因此这组差异同时包含损失方向，无法识别轨迹刷新的收益。

| 方法 | 32 次决策答对数 | 1.446 秒内答对数 |
|---|---|---|
| 继续 SFT | 111 | 110 |
| 固定分布 KD | 103 | 103 |
| 候选内教师筛选 | 106 / 103 / 105 | 106 / 102 / 105 |
| 选项反向 KL | 109 | 108 |
| 单步 GRPO | 109 / 105 / 109 | 107 / 109 / 103 |

确定性组各跑一次，采样组依次使用 123、456、789。每题四个候选，筛选与 GRPO 各多生成 128 个动作。记录中的 opd-123 为选项反向 KL，训练保留原模型精度，复测仅改变评测时的选项投影。等时对照按首轮最短训练时间选最后一个完整更新，离线缓存、评估和存盘单列或排除。筛选复测在另一时段复用上限，时间差也受机器负载影响。

**纠错** 首轮 rs_sft 在采样前已将目标设为标准答案。四个候选全错时只记录回退标记，三个种子分别出现 10、11、9 次。三个种子每步保存的适配器共 96 份，与继续 SFT 对应步的权重逐字节相同。复测将选择范围限定在实际候选中，取教师概率最高者。每组 32 个标签中有 21 个正确。两轮同时改变了评分依据与回退策略，分差反映整个筛选规则的变化。

**实验 2** 固定 3B 教师、全词表反向 KL、前 16 道解释型提示与 64 token 上限。每条回答等权，每步更新一次 LoRA。只有逐步刷新始终由当前学生采样。

| 生成轨迹的频率 | 版本最大滞后 | 三次有效 token | 答对数 |
|---|---|---|---|
| 固定 | 15 | 882 / 930 / 689 | 107 / 107 / 108 |
| 每四步 | 3 | 964 / 956 / 865 | 107 / 106 / 108 |
| 每步 | 0 | 964 / 911 / 925 | 107 / 106 / 108 |

更新次数相同，实际长度随采样变化。逐步刷新在三个种子中均未超过固定轨迹。每次运行的 95% 区间使用同题配对重采样 2000 次，估计抽题波动。三个种子的分数分别列出，保留训练波动。

**逐题核对刷新频率**　种子 123 下，逐步刷新相对固定轨迹改对第 142 题、改错第 126 题，第 39 题换成另一错误选项。456 只在第 180 题退化，789 的预测一致。按种子直接配对得到的 95% 区间依次为 [−1.54, 1.54]、[−1.54, 0]、[0, 0] 个百分点。`refresh.json` 中的区间采用共同 SFT 参照。

### 评分与选项顺序复测

[原始 BF16 结果](../results/original_bf16/week27_methods/)中继续 SFT 与选项反向 KL 同为 110 题，改善和退化分别为 10/6、4/0。复查发现末层点积舍入导致最高分并列。固定权重，仅将选项投影改为 FP32。跨 66 组的 18,112 次判定中，[252 次并列](../results/week27_methods/ties.csv)有 132 次选择改变，其余判定不变。同一输入的 FP64 点积与 FP32 的选择全部一致。[两种评分对照](../results/week27_methods/projection.csv)保留原始和复测得失。继续 SFT 变为 111 题（9/7），选项反向 KL 为 109 题（1/1）。

继续 SFT 改变的 24 题中有 19 题改选 C，训练标签里 C 占 11/32。为区分原顺序下的增益与选项位置影响，剔除 E 指代“以上”的第 136、151 题，将其余 193 题循环平移五种位置并还原答案。相对 SFT 起点，继续 SFT 的净变化为 +2、−1、+5、+3、−3 题，选项反向 KL 为 0、−1、+4、+2、−4 题。变化方向随排列而异。五次排列共享题目，[2,895 条预测](../results/week27_methods/rotation_predictions.jsonl)对应三个检查点，无法据此把变化单独归因于训练标签分布。

已有各步权重时运行 `bash phase2/week27/run_week27.sh --rotation-only` 可单独复测[轮换结果](../results/week27_methods/rotation.json)。

[初轮与预算](../results/week27_methods/statistics.json) · [筛选复测](../results/week27_methods/reselect.json) · [刷新对照](../results/week27_methods/refresh.json)

## 执行

沿用 Week 23–24 本地权重与数据，将 [0.5B 版 Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) 的权重、配置和词表放在 `models/adaptstack/Qwen2.5-0.5B-Instruct`。此入口同时生成 Week 28 和 Week 30 的对照结果。

```bash
bash phase2/week27/run_week27.sh
```

检查周目录和脚本

```bash
.venv/bin/python phase2/week27/validate_week27.py --scope code
```

复核交付物与测试

```bash
.venv/bin/python phase2/week27/validate_week27.py --scope complete
.venv/bin/python -m unittest discover -s phase2/week27/tests -v
```

## 交付物

- `adaptstack/experiments/week27_methods.yaml`
- `results/week27_methods/predictions.jsonl`
- `results/week27_methods/statistics.json`
- `results/week27_methods/reselect.json` 与 `reselect_predictions.jsonl`
- `results/week27_methods/refresh.json`
- `results/week27_methods/projection.csv` 与 `ties.csv`
- `week27/rotation.py`、`results/week27_methods/rotation.json` 与 `rotation_predictions.jsonl`

## 自测题

1. 筛选造成的样本数变化会怎样影响比较？
2. 哪些对照能单独反映刷新频率的作用？
3. 单次训练的题目区间能否反映种子波动？

## 验收清单

- [x] 运行脚本能区分成功与失败
- [x] 交付路径与本周产物一致
- [x] 测试通过
- [x] 记录实际结果、问题、调整与复测依据
