#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 HF_HUB_OFFLINE=1
exec runs/adaptstack/vllm-env/bin/vllm serve "$PWD/models/adaptstack/Qwen2.5-3B-Instruct" \
  --served-model-name teacher --host 127.0.0.1 --port 49325 --max-model-len 768 \
  --max-num-seqs 4 --max-num-batched-tokens 1536 --gpu-memory-utilization 0.25 \
  --no-enable-prefix-caching --enforce-eager --disable-uvicorn-access-log
