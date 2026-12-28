# Week 26：后训练工程与策略同步

> 目标：将对齐过的教师信号接入 verl，检查真实采样、打分和更新的版本关系。
> 状态：本地 vLLM Metal、verl 损失与 MLX 学生已联调，两种更新均完成恢复复测

### Day 1–2

先做同步短训练，记录采样和更新所用的策略版本、回复掩码与有效 token 数。

### Day 3–4

分别配置教师 Top-K 前向 KL 和基于采样 logprob 的策略梯度，用固定输入对照本地定义一致的量。

### Day 5

模拟检查点恢复，比较下一步损失。拆分生成、通信、教师评分和更新耗时，按实际设备报告运行规模。

## 任务清单

- [x] w26-1 串联采样与更新
- [x] w26-2 核对损失和策略版本
- [x] w26-3 验证恢复与计时

## 实验记录与复测

教师接收当前学生的完整 token 序列。回答位置以外的项不参与损失。CPU 上的 verl 0.10.0 使用真实 `distillation_loss`，对所选 logprob 求导。MLX 用相同学生参数重算这些值，将导数传回 LoRA，以 Adam 更新。采样种子为 123 加策略版本。该路径覆盖 verl 损失和聚合，分布式 Trainer、Ray 调度和分片训练未运行。

| 设置 | 更新与位置 | 采样 / 教师 RPC / 更新（秒） | 第 2 步恢复后下一步损失 | 最大权重差 |
|---|---|---|---:|---:|
| forward_kl_topk，K=20 | 4 / 100 | 1.202 / 1.089 / 0.445 | 1.171636 | 0 |
| k1，单次策略更新 | 4 / 100 | 1.187 / 0.483 / 0.438 | 1.295145 | 0 |

**纠错与复测**　[初轮](../results/week26_training/initial/run_summary.json)使用本地截断前向项和对数概率代理损失。核对 [verl OPD](https://verl.readthedocs.io/en/latest/algo/opd.html) 后，改为直接接入框架。Top-K 的部分和可能为负，框架对 100 个回答位置中的 1 个截到零。k1 采用分离梯度的奖励 log p − log q 与新旧策略比，初始比值为 1。初轮与复测的标量定义不同，不能按大小判断训练优劣。

复测时逐步与 NumPy 计算对照，最大标量差小于 0.000001，选中 logprob 的解析导数与框架梯度最大差为 0。恢复学生、Adam、版本及种子后，两组下一步采样与参数均重现。逐请求读取本机 vLLM 指标。Top-K 与 k1 引擎累计执行 0.905 与 0.468 秒，排队各小于 0.001 秒。RPC 扣除引擎和排队后分别为 0.184 与 0.016 秒，包含 HTTP 传输、接口处理和序列化。首次调用包含预热开销。

[逐步记录](../results/week26_training/run_summary.json) · [重载结果](../results/week26_training/resume.json)

### 从服务返回值到更新的复核

Week 25 的 Top-20 部分和保留原符号，直接与训练损失对比会混入截零操作。按版本逐步核对两条 4 步记录，每条覆盖 100 个回答位置。前向组有 1 个负项，截零后该位置的梯度也为零。采样组的 k1 奖励只使用采到的 token，梯度来自策略比。两组标量与独立公式的最大差分别为 1.74 × 10⁻⁷ 和 3.58 × 10⁻⁷。

[OPD 示例](../adaptstack/notebooks/opd.ipynb)将版本 2 恢复后的下一步与连续训练记录逐项比较，损失分别为 1.17164 与 1.29515，采样相同，最大权重差为 0。该复核沿用已保存的训练与恢复记录。

## 执行

按 Week 25 启动本地教师。训练使用 Week 23 的 MLX 环境，另需 PyTorch 与 verl。实测 torch 2.11、verl 0.10.0、tensordict 0.10.0、Ray 2.61.0，脚本优先读取独立的 `runs/adaptstack/verl-lib`，也可从当前 Python 环境导入。

以下命令对应本机已有 MLX、torch、transformers、datasets、accelerate、peft 和 PyYAML 的环境，补充 CPU 损失路径需要的包，避免覆盖训练环境。独立服务需保持空闲，计时通过每次请求前后的指标差计算。

```bash
uv pip install --python .venv/bin/python --target runs/adaptstack/verl-lib --no-deps \
  verl==0.10.0 ray==2.61.0 tensordict==0.10.0 torchdata==0.11.0 \
  hydra-core==1.3.8 omegaconf==2.4.0 antlr4-python3-runtime==4.9.3 \
  codetiming orjson pybind11 pylatexenc msgpack cloudpickle importlib_metadata \
  pyvers==0.1.0 protobuf zipp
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
- `week26/bridge.py` 与 `run.py`

## 自测题

1. 如何测量采样落后的版本数？
2. 哪些量能与本地反向 KL 直接比较？
3. 恢复后怎样识别旧轨迹？

## 验收清单

- [x] 运行脚本能区分成功与失败
- [x] 交付路径与本周产物一致
- [x] 测试通过
- [x] 记录实际结果、问题、调整与复测依据
