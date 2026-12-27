# Week 25：在线教师服务与数值对齐

> 目标：将本地同前缀计算作为参照，定位独立服务引入的差异。
> 状态：计划中，执行入口为预留脚本

### Day 1–2

用 Week 24 的短轨迹构造固定输入，包含结束符、长短样本和跨批次填充。

### Day 3–4

对照 vLLM 返回的 prompt logprob 与本地参考值，核查首位置、缺失值和温度。

### Day 5

逐位置比较概率误差与返回覆盖率，复测不同批量，整理可重放的请求和响应。

## 任务清单

- [ ] w25-1 导出固定轨迹与参考值
- [ ] w25-2 接入 vLLM 教师评分
- [ ] w25-3 复测覆盖率与数值偏差

## 执行

```bash
bash phase2/week25/run_week25.sh
```

检查周目录和脚本

```bash
.venv/bin/python phase2/week25/validate_week25.py --scope code
```

复核交付物与测试

```bash
.venv/bin/python phase2/week25/validate_week25.py --scope complete
.venv/bin/python -m unittest discover -s phase2/week25/tests -v
```

## 交付物

- `adaptstack/src/adaptstack/inference/vllm_deploy/runner.py`
- `results/week25_serving/parity.json`

## 自测题

1. 首个回答 token 对应哪个前缀？
2. Top-K 未覆盖采样 token 时可计算什么？
3. 如何区分精度与模板差异？

## 验收清单

- [ ] 运行脚本能区分成功与失败
- [ ] 交付路径与本周产物一致
- [ ] 测试通过
- [ ] 记录实际结果、问题、调整与复测依据
