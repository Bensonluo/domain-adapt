import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import numpy as np
from adaptstack.agent.task import cases, expert, grade, visible
from week41.routes import check
from week42.direct import by_metadata

root = Path("phase3/results")


def rows(path):
    return [json.loads(x) for x in (root / (path + ".jsonl")).read_text().splitlines()]


def top(p):
    return "ABCDE"[np.argmax(p)]


def ok(r):
    return int(r["reason"] == "ok")


def key(r):
    return (r["uid"], r["seed"])


def keyed(rs):
    return {key(r): r for r in rs}


def samples(split):
    return {c.uid: c for c in cases(split)}


def missing(c):
    return c.target not in c.initial()


def letter(c):
    return "ABC"[c.target - 1]


dev = samples("dev")
test = samples("test")
pool = samples("train")
sets = {**dev, **test, **pool, **samples("new")}


def prep(r):
    return sets[r["uid"]]


def ismissing(c):
    return c.docs[c.target - 1].code == "缺失"


def first(r):
    return r["actions"][0][0]


def selected(rs):
    return [r for r in rs if missing(prep(r))]


def paired(a, b):
    return Counter((ok(r), ok(s)) for r, s in zip(a, b, strict=True))


def keepby(rs, fn):
    items = defaultdict(list)
    for r in rs:
        items[fn(r)].append(r)
    return items


out = Path(sys.argv[1]) if len(sys.argv) > 1 else root / "review"


def read_local(stem):
    return [json.loads(s) for s in (out / (stem + ".jsonl")).read_text().splitlines()]


def interval(a, b):
    left = keyed(a)
    right = keyed(b)
    assert len(left) == len(a) == len(right) == len(b) and left.keys() == right.keys()
    grouped = defaultdict(list)
    for k, v in left.items():
        grouped[k[0]].append(ok(right[k]) - ok(v))
    diffs = [mean(g) for g in grouped.values()]
    z = np.random.default_rng(35).choice(diffs, (4000, len(diffs))).mean(1)
    return round(mean(diffs) * 100, 3), np.percentile(z * 100, [2.5, 97.5]).round(2).tolist()


def ignore_request(c):
    # Ignore the first line entirely. Infer the slot from the directory alone.
    directory, hits = c.request().splitlines()[1:3]
    parts = re.findall(r"(\d+)号 (站\d+) v(\d+)", directory)
    site = Counter(x[1] for x in parts).most_common(1)[0][0]
    ver = Counter(x[2] for x in parts).most_common(1)[0][0]
    (k,) = [k for k, s, v in parts if s == site and v == ver]
    available = {j: x for j, x in re.findall(r"(\d+)号 站\d+ v\d+ 归档区=(缺失|[XYZ])", hits)}
    path = []
    if k in available:
        val = available[k]
    else:
        path.append("ABC"[int(k) - 1])
        val = c.fetch(int(k)).split("=")[-1]
    return path + ["D" if val == "缺失" else "E" + k + val]


for name in ["train", "dev", "test", "new"]:
    cs = cases(name)
    matches = 0
    for c in cs:
        ref = by_metadata(
            c.site,
            c.version,
            [(d.site, d.version) for d in c.docs],
            {i: c.fetch(i) for i in c.initial()},
            c.fetch,
        )
        path = ignore_request(c)
        matches += int(grade(c, path) == "ok" and ref == path == expert(c))
    print(
        name,
        "shortcut and rule match expert",
        matches,
        len(cs),
        "conflict target first",
        Counter(c.initial()[0] == c.target for c in cs if c.kind == "conflict"),
    )

orig = rows("week36/sft")
for label, g in keepby(rows("week37/replay"), lambda r: r["intervention"]).items():
    print(
        label,
        interval(orig, g),
        "gains by type",
        Counter(prep(r).kind for r in g if ok(r) > ok(keyed(orig)[key(r)])),
    )
judge = rows("week37/judge")
for order in ["YN", "NY"]:
    print(
        "judge",
        order,
        Counter(
            (r["rule"], r["positive"]) for r in judge if r["order"] == order and r["seed"] == 123
        ),
    )
for key0 in ["full", "gate"]:
    for s in [123, 456, 789]:
        steps = rows(f"week38/{key0}-{s}/steps")
        paths = [
            (pool[k], seq)
            for r in steps
            for k, seq in zip(r["ids"], r["actions"], strict=True)
            if missing(pool[k])
        ]
        wrongs = [(c, x) for c, x in paths if x[0] in ("A", "B", "C") and letter(c) != x[0]]
        print(
            "training",
            key0,
            s,
            len(paths),
            "wrong first",
            len(wrongs),
            "post-error positions",
            sum(c.target not in visible(c, x[:i]) for c, x in wrongs for i in range(1, len(x))),
        )
for k in ["demo", "full", "gate", "defer", "externalplus", "selfplus"]:
    a = rows("week39/test-" + k + "-123")
    print(
        k,
        "test total, filled, verified missing, all D",
        sum(map(ok, a)),
        sum(ok(r) for r in a if not ismissing(prep(r))),
        sum(ok(r) for r in a if ismissing(prep(r))),
        sum(r["actions"][-1] == "D" for r in a),
        "vs full",
        interval(rows("week39/test-full-123"), a),
    )
    g = read_local(k + "-0")
    w = read_local(k + "-1") + read_local(k + "-2")
    assert len(g) == 40 and len(w) == 80
    for r in g + w:
        c = prep(r)
        assert (
            missing(c)
            and first(r) == "ABC"[(c.target - 1 + r["shift"]) % 3]
            and grade(c, r["actions"]) == r["reason"]
        )
    print(
        "controlled prefix",
        k,
        "correct then success",
        sum(map(ok, g)),
        "wrong then sees target",
        sum(prep(r).target in visible(prep(r), r["actions"]) for r in w),
        "wrong then success",
        sum(map(ok, w)),
        "incl D",
        sum(ismissing(prep(r)) and ok(r) for r in w),
    )

for key0 in ["teacher", "demo"]:
    ref = rows("week39/" + ("strong" if key0 == "teacher" else "small") + "-fixed")
    original = {r["uid"]: r for r in ref if r["extra"]}
    for mode in ["original", "reversed", "swap", "masked"]:
        rs = read_local("content-" + key0 + "-" + mode)
        if mode == "original":
            print(
                "max first projection difference",
                max(abs(p - q) for r in rs for p, q in zip(original[r["uid"]]["p"], r["p"])),
            )
        g = selected(rs)
        print(
            key0,
            mode,
            "length deltas",
            Counter(r["delta"] for r in rs),
            "hits",
            sum(top(r["p"]) == letter(prep(r)) for r in g),
            "stop",
            mean(sum(r["p"][3:]) for r in g),
        )
for k in ["teacher-False", "teacher-True"]:
    rs = selected(read_local(k))
    print("rotated", k, Counter((r["target"], r["top"]) for r in rs))
for p in sorted(out.glob("query-*.jsonl")):
    rs = read_local(p.stem)
    print(
        p.stem,
        "first",
        Counter(r["preferred"] for r in rs),
        "read only",
        Counter(r["read_top"] for r in rs),
        "correct",
        sum(r["preferred"] == r["target"] for r in rs),
        "among reads",
        sum(r["read_top"] == r["target"] for r in rs),
    )

raw = rows("week41/test-small")
A, B = [{r["uid"]: r for r in raw if r["mode"] == m} for m in ["small", "retry"]]
for a, b in [(A, B), (B, A)]:
    g = [r if check(prep(r), r) == "submitted" else b[k] for k, r in a.items()]
    print(
        "retry order",
        next(iter(a.values()))["seed"],
        "success",
        sum(map(ok, g)),
        "changes",
        paired(list(a.values()), g),
    )
