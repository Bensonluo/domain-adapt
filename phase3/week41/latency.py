"""Repeat selected routes serially with resident models. Never adjust thresholds here."""

import time
from statistics import median

import numpy as np
from adaptstack.agent.policy import load, play
from study import cases, read, write
from week41.routes import SMALL, check


def run():
    small = load(SMALL)
    teacher = load("teacher")
    for net in [small, teacher]:
        play(net, cases("train")[:1], 123)
    # Compare with the original traces to check that the isolated timing describes the same decisions.
    reference = {m: read(f"week41/test-{m}-routes.jsonl") for m in ("small", "retry", "strong")}
    times = []
    for i, c in enumerate(cases("test")):
        start = time.perf_counter()
        first = play(small, [c], 123)[0]
        mid = time.perf_counter()
        last = first if check(c, first) == "submitted" else play(small, [c], 456)[0]
        finish = time.perf_counter()
        big = play(teacher, [c], 123)[0]
        end = time.perf_counter()
        for name, r, elapsed in [
            ("small", first, mid - start),
            ("retry", last, finish - start),
            ("strong", big, end - finish),
        ]:
            old = reference[name][i]
            assert (
                old["uid"] == c.uid
                and old["actions"] == r["actions"]
                and old["reason"] == r["reason"]
            )
            times.append(dict(uid=c.uid, policy=name, elapsed=elapsed, actions=r["actions"]))
    write("week41/serial.jsonl", times)
    for name in reference:
        seq = [r["elapsed"] for r in times if r["policy"] == name]
        print(name, median(seq), np.percentile(seq, 95), sum(seq), flush=True)


if __name__ == "__main__":
    run()
