"""Derive paired changes without treating repeated attempts as independent tasks."""

import json
import math
from collections import Counter, defaultdict
from statistics import mean

import numpy as np
from adaptstack.agent.task import KINDS, LIMIT, cases, visible
from study import OUT, SEEDS, read, write


def keyed(rows):
    result = {(r["uid"], r["seed"]): r for r in rows}
    if len(rows) != len(result) or not rows:
        raise ValueError("empty/duplicate trajectory")
    return result


def ok(row):
    return int(row["reason"] == "ok")


def compare(a, b):
    x, y = keyed(a), keyed(b)
    if x.keys() != y.keys():
        raise ValueError("unpaired observations")
    changes = defaultdict(list)
    for key, r in x.items():
        changes[key[0]].append(ok(y[key]) - ok(r))
    diffs = [mean(v) for v in changes.values()]
    dist = np.random.default_rng(35).choice(diffs, (4000, len(diffs))).mean(axis=1)
    return dict(
        n=len(a),
        before=sum(map(ok, a)),
        after=sum(map(ok, b)),
        gain=sum(not ok(r) and ok(y[k]) for k, r in x.items()),
        loss=sum(ok(r) and not ok(y[k]) for k, r in x.items()),
        interval_pp=np.round(np.percentile(dist, [2.5, 97.5]) * 100, 2).tolist(),
    )


def score(rows):
    seen = keyed(rows)
    ids = {i for i, _ in seen}
    if set(seen) != {(x, s) for x in ids for s in SEEDS}:
        raise ValueError("missing repeat")
    total = sum(map(ok, rows))
    requests = sum(1 + min(LIMIT, r["calls"]) for r in rows)
    return dict(
        attempts=len(rows),
        ok=total,
        field_only=sum(r["field"] for r in rows),
        first=sum(ok(r) for r in rows if r["seed"] == 123),
        always=sum(all(ok(seen[x, s]) for s in SEEDS) for x in ids),
        ever=sum(any(ok(seen[x, s]) for s in SEEDS) for x in ids),
        requests=requests,
        requests_per_success=requests / total if total else None,
        errors=dict(Counter(r["reason"] for r in rows)),
    )


def replay():
    base = read("week36/sft.jsonl")
    rows = read("week37/replay.jsonl")
    result = {}
    missing = {c.uid for c in cases("dev") if c.target not in c.initial()}
    for k in ("control", "lookup", "action", "placebo", "terminal"):
        group = [r for r in rows if r["intervention"] == k]
        result[k] = dict(
            **compare(base, group), recovered=sum(ok(r) for r in group if r["uid"] in missing)
        )
    ballots = read("week37/judge.jsonl")
    one, two = [[r for r in ballots if r["order"] == order] for order in ("YN", "NY")]
    first, second = keyed(one), keyed(two)
    if first.keys() != second.keys():
        raise ValueError("unpaired ballots")
    result["judge"] = dict(
        changes=sum(x["positive"] != second[k]["positive"] for k, x in first.items()),
        samples=len(one),
        first_only=[
            sum(r["positive"] == r["rule"] for r in g if r["seed"] == 123) for g in (one, two)
        ],
        agreement=[sum(r["positive"] == r["rule"] for r in g) for g in (one, two)],
    )
    return result


def profiles(rows, baseline):
    by = {c.uid: c for c in cases("dev")}
    counts = {}
    for kind in KINDS:
        g = [r for r in rows if r["kind"] == kind]
        group = compare([r for r in baseline if r["kind"] == kind], g)
        counts[kind] = dict(
            group, reads=sum(min(r["calls"], LIMIT) for r in g), seen=sum(r["seen"] for r in g)
        )
    natural = [
        r
        for r in rows
        if r["actions"][0] in ("A", "B", "C")
        and "ABC".index(r["actions"][0]) + 1 != by[r["uid"]].target
    ]
    return dict(
        **compare(baseline, rows),
        by_kind=counts,
        wrong_first=len(natural),
        corrected_after_wrong=sum(map(ok, natural)),
        recovered=sum(ok(r) for r in rows if r["kind"] not in ("clean", "conflict")),
        calls=sum(min(LIMIT, r["calls"]) for r in rows),
        stops=sum(r["actions"][0] == "D" for r in rows),
    )


def recompute_kl(r):
    if len(r["student"]) != len(r["positions"]):
        raise ValueError("missing distribution")
    terms = []
    for q, p, m in zip(r["student"], r["teacher"], r["active"], strict=True):
        if abs(sum(q) - 1) > 1e-5 or abs(sum(p) - 1) > 1e-5:
            raise ValueError("normalization")
        if m:
            terms.append(sum(a * math.log(a / b) for a, b in zip(q, p, strict=True) if a > 0))
    return mean(terms)


def training(steps):
    pool = {c.uid: c for c in cases("train")}
    missing = []
    weighted = active = 0
    for r in steps:
        for (b, i, j), p in zip(r["positions"], r["teacher"], strict=True):
            c = pool[r["ids"][b]]
            if j == 0 and c.target not in visible(c, r["actions"][b][:i]):
                missing.append((p[3] + p[4], p[c.target - 1], r["actions"][b][i][0] in "DE"))
        weighted += r["loss"] * sum(r["active"])
        active += sum(r["active"])
    return dict(
        active=active,
        total=sum(len(r["active"]) for r in steps),
        calls=sum(len(a) - int(a[-1][0] in "DE") for r in steps for a in r["actions"]),
        mean_kl=weighted / active,
        unseen=len(missing),
        teacher_stop=mean(x[0] for x in missing),
        exact_read=mean(x[1] for x in missing),
        sampled_stop=sum(x[2] for x in missing),
        first_norm=steps[0]["norm"],
        skipped=sum(r.get("skipped", False) for r in steps),
    )


def summary():
    result = {}
    for name in ["base", "sft", "teacher", "opd"]:
        result[name] = score(read(f"week36/{name}.jsonl"))
    write("week36/summary.json", result)
    write("week37/summary.json", replay())
    warm = read("week38/demo-123/dev.jsonl")
    original = warm[:60]
    fp32 = read("week39/frozen-fp32.jsonl")
    results = {
        "demo": score(warm),
        "frozen": profiles(original, original),
        "frozen-fp32": profiles(fp32, fp32),
    }
    for week in [38, 39]:
        for f in sorted((OUT / f"week{week}").glob("*/summary.json")):
            if f.parent.name == "demo-123":
                continue
            folder = f.parent.relative_to(OUT)
            data = json.loads(f.read_text())
            results[f.parent.name] = dict(
                **profiles(read(folder / "dev.jsonl"), fp32 if data.get("fp32") else original),
                train=training(read(folder / "steps.jsonl")),
            )
    write("week39/comparisons.json", results)


if __name__ == "__main__":
    summary()
