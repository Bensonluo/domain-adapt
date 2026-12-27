# Week 26：后训练工程与策略同步

> 目标：将对齐过的教师信号接入 verl，检查真实采样、打分和更新的版本关系。
> 状态：计划中，执行入口为预留脚本

### Day 1–2

先做同步短训练，记录采样和更新所用的策略版本、回复掩码与有效 token 数。

### Day 3–4

分别配置教师 Top-K 前向 KL 和基于采样 logprob 的策略梯度，用固定输入对照本地定义一致的量。

### Day 5

模拟检查点恢复，比较下一步损失。拆分生成、通信、教师评分和更新耗时，按实际设备报告运行规模。

## 任务清单

- [ ] w26-1 串联采样与更新
- [ ] w26-2 核对损失和策略版本
- [ ] w26-3 验证恢复与计时

## 执行

```bash
bash phase2/week26/run_week26.sh
```

检查周目录和脚本

```bash
.venv/bin/python phase2/week26/validate_week26.py --scope code
```

复核交付物与测试

```bash
.venv/bin/python phase2/week26/validate_week26.py --scope complete
.venv/bin/python -m unittest discover -s phase2/week26/tests -v
```

## 交付物

- `adaptstack/configs/verl_opd.yaml`
- `results/week26_training/run_summary.json`
- `results/week26_training/resume.json`

## 自测题

1. 如何测量采样落后的版本数？
2. 哪些量能与本地反向 KL 直接比较？
3. 恢复后怎样识别旧轨迹？

## 验收清单

- [ ] 运行脚本能区分成功与失败
- [ ] 交付路径与本周产物一致
- [ ] 测试通过
- [ ] 记录实际结果、问题、调整与复测依据
