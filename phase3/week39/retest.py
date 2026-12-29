"""FP32 matched task-order retest. Compare the original student without an update."""

import mlx.core as mx
from adaptstack.agent.policy import evaluate, load
from study import CACHE, cases, write
from week38.train import ARMS, train

if __name__ == "__main__":
    net = load(str(CACHE / "demo-123.safetensors"))
    net[0].set_dtype(mx.float32)
    rows = evaluate(net, cases("dev"), [123])
    write("week39/frozen-fp32.jsonl", rows)
    del net
    for arm in ARMS:
        train(arm, 123, name=f"fp32-{arm}", fp32=True)
