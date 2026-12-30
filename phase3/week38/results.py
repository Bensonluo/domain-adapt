"""Regrade every held-out suffix. Bootstrap paired differences by whole directory."""

from collections import Counter, defaultdict
from statistics import mean
import numpy as np
from study import SEEDS, read, write
from week35.registry import tasks, READ, wrong

ARMS = ("fixed", "online", "decision", "raw", "preview", "natural", "forward", "repair")
MODES = ("natural", "right", "wrong1", "wrong2", "wrong3")
TEST = {c.uid: c for c in tasks("test")}


def number(row):
    return int(row["reason"] == "ok")


def collect(name, version="v2"):
    log = read(f"{version}/{name}/test.jsonl")
    paired = {}
    for r in log:
        c = TEST[r["uid"]]
        mode = r["mode"]
        a = r["actions"]
        assert c.grade(a) == r["reason"]
        if mode != "natural":
            assert a[0] == (c.key if mode == "right" else wrong(c, int(mode[-1])))
        assert "".join(a[int(mode != "natural") :]) == "".join(t["token"] for t in r["tokens"])
        key = (c.uid, mode, r["seed"])
        assert key not in paired
        paired[key] = r
    assert set(paired) == {(uid, m, d) for uid in TEST for m in MODES for d in (123, 456)}
    return paired


def profile(log):
    result = {}
    for mode in ("natural", "right", "wrong"):
        group = [r for (_, m, _), r in log.items() if m.startswith(mode)]
        wrong_first = [
            r
            for r in group
            if r["actions"][0] in tuple(READ) and r["actions"][0] != TEST[r["uid"]].key
        ]
        kinds = defaultdict(list)
        for r in group:
            kinds[TEST[r["uid"]].kind].append(number(r))
        result[mode] = dict(
            n=len(group),
            ok=sum(map(number, group)),
            first_correct=sum(r["actions"][0] == TEST[r["uid"]].key for r in group),
            wrong_first=len(wrong_first),
            reread=sum(TEST[r["uid"]].key in r["actions"][1:4] for r in wrong_first),
            recovered=sum(map(number, wrong_first)),
            errors=dict(Counter(r["reason"] for r in group)),
            by_kind={k: [sum(v), len(v)] for k, v in kinds.items()},
            by_slot={a: sum(number(r) for r in group if TEST[r["uid"]].key == a) for a in "ABCD"},
            calls=sum(sum(a in tuple(READ) for a in r["actions"][:4]) for r in group),
        )
    return result


def bootstrap(a, b, mode):
    # Keep all draws, train seeds, requested versions and forced slots together.
    diff = defaultdict(list)
    for seed in SEEDS:
        left, right = a[seed], b[seed]
        assert left.keys() == right.keys()
        for k, r in left.items():
            if k[1].startswith(mode):
                diff[TEST[k[0]].group].append(number(right[k]) - number(r))
    assert len(diff) == 18 and len({len(v) for v in diff.values()}) == 1
    grouped = [mean(diff[k]) for k in sorted(diff)]
    dist = np.random.default_rng(35).choice(grouped, (4000, len(grouped))).mean(1)
    return dict(
        pp=round(mean(grouped) * 100, 2),
        interval=np.round(np.percentile(dist, [2.5, 97.5]) * 100, 2).tolist(),
    )


def summary():
    warm = collect("warm")
    logs = {"warm": dict.fromkeys(SEEDS, warm)}
    per_run = {"warm": profile(warm)}
    for arm in ARMS:
        logs[arm] = {}
        for seed in SEEDS:
            name = f"{arm}-{seed}"
            logs[arm][seed] = collect(name)
            per_run[name] = profile(logs[arm][seed])
    comparisons = {}
    for a, b in [
        ("fixed", "online"),
        ("online", "forward"),
        ("warm", "forward"),
        ("warm", "repair"),
        ("forward", "repair"),
        ("online", "decision"),
        ("natural", "online"),
        ("raw", "preview"),
        ("warm", "raw"),
        ("warm", "preview"),
        ("warm", "online"),
        ("warm", "fixed"),
        ("warm", "natural"),
        ("warm", "decision"),
    ]:
        comparisons[f"{b} minus {a}"] = {
            m: bootstrap(logs[a], logs[b], m) for m in ("natural", "right", "wrong")
        }
    guard = {(r["uid"], r["mode"], r["seed"]): r for r in read("v2/recover.jsonl")}
    assert guard.keys() == warm.keys()
    guard_change = {
        m: bootstrap(logs["warm"], dict.fromkeys(SEEDS, guard), m)
        for m in ("natural", "right", "wrong")
    }
    return dict(
        runs=per_run, comparisons=comparisons, external=profile(guard), external_change=guard_change
    )


if __name__ == "__main__":
    results = summary()
    write("v2/summary.json", results)
    for key, r in results["runs"].items():
        print(key, [(r[m]["ok"], r[m]["reread"]) for m in ("natural", "right", "wrong")])
    for k, v in results["comparisons"].items():
        print(k, v)
