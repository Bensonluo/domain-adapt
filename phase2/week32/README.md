# Week 32：可视化 Demo 与实验分析

> 目标：从同一道题出发，展示模型答案、教师反馈、训练成本和方法选择之间的联系。
> 状态：完成离线回放、容器与桌面和手机宽度测试

### Day 1–2

从 Week 27–31 的逐题结果中选取改善、退化与无变化的样本，关联同一检查点、生成设置和性能记录。

### Day 3–4

开发多配置对比界面，展示回答差异、逐位置 KL、截断和耗时。区分已存轨迹回放与实时生成。

### Day 5

整理 3–5 个有数据依据的观察，提供反例。验证本地运行、异常输入与容器配置，单独记录线上部署状态。

## 任务清单

- [x] w32-1 整理对照案例与实验发现
- [x] w32-2 实现回答和轨迹的交互对比
- [x] w32-3 呈现性能与质量取舍
- [x] w32-4 验证本地 Demo 与部署配置

## 实验记录与复测

起始例子比较 Week 23 与 Week 24 的 195 道 CMB 开发题。交换模型后，原本的四道退化题会进入改善组。过滤器可能返回空集合，页面此时给出空结果提示并停用翻页。

评测集还可切换到 MedQA、法律和通用题。法律评测可单独选择法律训练的两个检查点。训练轨迹来自另一批 CMExam 题目。将两者分区，保留训练题号、更新步和位置，避免把某段训练 KL 误解为开发题改错原因。教师吞吐按相同生成长度展示，教师质量来自独立的 CMB 评分。

**复测记录**　原页面使用固定的 3B 教师列和等时提示。选择 0.5B 模型时，教师选项与该训练组不符，SFT 对 OPD 96 也会显示 1.446 秒预算。现在按模型选择教师，混合教师对照分别标注，只有等时组显示时间上限。Chrome 在 1366 和 390 像素宽度下重放四个数据集。第 142 题中 0.5B 选 B、3B 选 C，交换起点与对照后仍与对应教师一致。法律迁移的退化筛选为空，翻页自动停用。

[本地单页](../adaptstack/demo/index.html) · [五个案例](../results/week32_demo/insights.md) · [实测记录](../results/week32_demo/deployment_report.md)

## 执行

默认生成可直接打开的单页。追加 `--serve` 启动本机回放。

```bash
bash phase2/week32/run_week32.sh
```

检查周目录和脚本

```bash
.venv/bin/python phase2/week32/validate_week32.py --scope code
```

复核交付物与测试

```bash
.venv/bin/python phase2/week32/validate_week32.py --scope complete
.venv/bin/python -m unittest discover -s phase2/week32/tests -v
```

## 交付物

- `adaptstack/demo/app.py`
- `adaptstack/demo/Dockerfile`
- `adaptstack/demo/nginx.conf`
- `results/week32_demo/insights.md`
- `results/week32_demo/deployment_report.md`
- `adaptstack/demo/template.html` 与本地生成的 `index.html`

## 自测题

1. 怎样定位教师与学生首次明显分歧的位置？
2. 高 KL 是否意味着答案错误？
3. 回放耗时与模型推理耗时如何区分？

## 验收清单

- [x] 运行脚本能区分成功与失败
- [x] 交付路径与本周产物一致
- [x] 测试通过
- [x] 记录实际结果、问题、调整与复测依据

## 复核记录 · 回放中识别被总数隐藏的变化

**问题和原因**　总数相同容易掩盖选项顺序敏感性。

**调整**　在 [回放](../adaptstack/demo/index.html#rotation) 中增加同题五次轮换、原始答案和教师独对题检查。

**复测**　193 题 × 5 种顺序 × 3 组共 2,895 条，按题号核对复原后的预测。
