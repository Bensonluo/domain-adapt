# Week 31：领域适配与跨域验证

> 目标：检验医疗任务上的变化能否延伸到新题型、第二领域和通用能力。
> 状态：完成 2131 道迁移题的配对评测与独立法律训练

### Day 1–2

实验 7 固定模型选择与解码设置，在未参与调参的 MedQA 四选题上评测，和 CMB 开发结果分列。

### Day 3–4

在法律题与通用题上比较原始学生、SFT 和 OPD；再用独立法律训练数据复跑，分开报告零样本迁移与流程复用。

### Day 5

按题目配对统计改善、退化和不变样本。选取分歧案例复核，分别记录自动判分、模型评审和可获得的人工复核。

## 任务清单

- [x] w31-1 实验 7 评测医疗任务迁移
- [x] w31-2 复用法律配置并检查通用能力保持
- [x] w31-3 核对分歧样本与跨域结论

## 实验记录与复测

[原始 BF16 评分](../results/original_bf16/week31_transfer/)中 MedQA 为 595、595、591，前两组有 16 题改变选项。法律题上两次医疗适配的选择相同，通用两科从 239 降至 237。四选与五选的评测原先各自计算末层点积，舍入会改变并列选项和分歧样本。改为共用 FP32 投影，保持三个检查点、题目和答案键不变。

复测 MedQA 为 590、592、589。医疗 OPD 相对 SFT 改善 7 题、退化 10 题，另有 5 道错项替换。法律题从 254 增至 255，变化来自 professional_law/test/78。通用两科从 238 降至 237。对所有学生配置重新取分歧并集，原来的 60 题变为 63 题，已用相同 3B 教师重新评分。逐题核对标签和 11 组配对区间。

法律流程从原始模型另起。过滤后的 14 道 dev 题用于训练，497 道 test 题用于评测。法律 SFT 与后续 OPD 从原评分的 257、251 变为 256、250。净变化仍为 −6，实际改善 1 题、退化 7 题。14 条回复共 28 个 token，只有字母与 EOS，观察长轨迹学习的空间有限。下轮可用包含检索、证据核对和纠错步骤的任务观察中间状态。

[逐题与区间](../results/week31_transfer/domain_boundary.md) · [模型选择与参考答案](../results/week31_transfer/predictions.jsonl)

## 执行

复用 Week 24 首次运行的适配器，执行 `.venv/bin/python phase2/week23/fetch.py medqa` 准备四选题，沿用 `phase1/data/cmmlu_local/{dev,test}` 中的五门科目。

```bash
bash phase2/week31/run_week31.sh
```

检查周目录和脚本

```bash
.venv/bin/python phase2/week31/validate_week31.py --scope code
```

复核交付物与测试

```bash
.venv/bin/python phase2/week31/validate_week31.py --scope complete
.venv/bin/python -m unittest discover -s phase2/week31/tests -v
```

## 交付物

- `adaptstack/configs/legal.yaml`
- `adaptstack/experiments/week31_transfer.yaml`
- `results/week31_transfer/statistics.json`
- `results/week31_transfer/domain_boundary.md`

- `results/week31_transfer/predictions.jsonl`

## 自测题

1. 中英文题库差异引入了哪些变量？
2. 换数据重训与不重训迁移分别验证什么？
3. 平均分改善时哪些能力可能退化？

## 验收清单

- [x] 运行脚本能区分成功与失败
- [x] 交付路径与本周产物一致
- [x] 测试通过
- [x] 记录实际结果、问题、调整与复测依据
