# Week 32：可视化 Demo 与实验分析

> 目标：从同一道题出发，展示模型答案、教师反馈、训练成本和方法选择之间的联系。
> 状态：计划中，执行入口为预留脚本

### Day 1–2

从 Week 27–31 的逐题结果中选取改善、退化与无变化的样本，关联同一检查点、生成设置和性能记录。

### Day 3–4

开发多配置对比界面，展示回答差异、逐位置 KL、截断和耗时。区分已存轨迹回放与实时生成。

### Day 5

整理 3–5 个有数据依据的观察，提供反例。验证本地运行、异常输入与容器配置，单独记录线上部署状态。

## 任务清单

- [ ] w32-1 整理对照案例与实验发现
- [ ] w32-2 实现回答和轨迹的交互对比
- [ ] w32-3 呈现性能与质量取舍
- [ ] w32-4 验证本地 Demo 与部署配置

## 执行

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

## 自测题

1. 怎样定位教师与学生首次明显分歧的位置？
2. 高 KL 是否意味着答案错误？
3. 回放耗时与模型推理耗时如何区分？

## 验收清单

- [ ] 运行脚本能区分成功与失败
- [ ] 交付路径与本周产物一致
- [ ] 测试通过
- [ ] 记录实际结果、问题、调整与复测依据
