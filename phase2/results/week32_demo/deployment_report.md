# 本地回放验证

在仓库根目录执行 `bash phase2/week32/run_week32.sh`，生成单文件 [index.html](../../adaptstack/demo/index.html)。直接在浏览器打开，或执行 `.venv/bin/python phase2/adaptstack/demo/app.py --serve` 后访问本机 8732 端口。构建仅依赖 Python 标准库，输入为已保存的逐题结果、训练轨迹和成本记录。

容器构建上下文只包含 demo 目录。镜像内只有 Nginx 配置与生成页面两项项目文件。

```bash
docker build --pull=false -t adaptstack-replay:local phase2/adaptstack/demo
docker run --rm -p 127.0.0.1:18732:80 adaptstack-replay:local
```

- 首轮容器验证使用本机 Docker + Nginx 1.30，首页返回 200，未定义路径返回 404。
- Chrome 1366 × 900 与 390 × 900。核对 CMB 195 题、MedQA 1273 题、法律 497 题、通用 361 题。原评分下复核 CMB 2 道退化题和法律独立训练的 6 道退化题，切换下一题、交换模型、空结果、不同时间预算、JSD 轨迹、指定位置和量化吞吐。无横向溢出或页面异常。
- 反转一组逐题输入的顺序，构建函数报告配对错误。原始行保留题号与概率，页面不展示原题与模型权重。

### FP32 版本复测

重新生成单页并用 Chrome 离线打开。两种窗口宽度下，四个数据集起点与对照分数分别为 109 → 105、592 → 589、254 → 255、238 → 237，无横向溢出。检查交换、空筛选、翻页、轨迹与成本切换。第 142 题显示 0.5B 选 B、3B 选 C。只有等时组显示 1.446 秒预算。另用本机 Nginx 1.30.5 断网容器只读挂载当前单页与配置。配置检查通过，`/` 和 `/index.html` 均返回 200，响应内容与本地 HTML 逐字节一致。未定义路径返回 404。

当前版本在本机回放，不调用推理服务。未部署到公网。
