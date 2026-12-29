"""Repeat the v1 queue experiment, rotating execution order within each block."""

from study import OUT, CACHE, write
from week40 import queue_run

BUDGET = 4.0
ORDERS = [(0, 1, 3), (1, 3, 0), (3, 0, 1)]

if __name__ == "__main__":
    write("v2/timing/design.json", dict(seconds=BUDGET, orders=ORDERS, steps=16))
    for i, order in enumerate(ORDERS):
        folder = f"v2/timing/r{i}"
        queue_run.SNAPSHOTS = CACHE / folder
        queue_run.write = lambda name, records: write(f"{folder}/{name}", records)
        for depth in order:
            assert not (OUT / folder / f"week40/q{depth}.jsonl").exists()
            queue_run.run(depth)
