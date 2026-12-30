"""Independent checks on the paired archive study. No MLX or model weights needed."""

from collections import Counter
from dataclasses import asdict
from itertools import groupby
import json
import math
import random
from statistics import mean

from adaptstack.agent.task import grade
from study import OUT, SEEDS, cases, read
from week35.registry import tasks, wrong, READ, FIELDS, solve, next_action, SPLITS
from week38.results import ARMS, summary
from week39.paired_audit import NEW, analyze
from week37.counterfactual import rotate
from week41.retry import fresh, keep, replay


def data(name):
    return json.loads((OUT / "v2" / name).read_text())


def test_grouped_requests():
    sites = set()
    for split, (n, _) in SPLITS.items():
        examples = tasks(split)
        stored = read(f"v2/{split}.jsonl")
        assert len(examples) == len(stored) == 4 * n
        for c, r in zip(examples, stored, strict=True):
            assert {k: r[k] for k in asdict(c)} == json.loads(json.dumps(asdict(c)))
            assert (
                c.request() == r["request"]
                and c.kind == r["kind"]
                and c.uid not in c.request()
            )
            assert solve(c) == r["actions"] and c.grade(solve(c)) == "ok"
            assert solve(c, blind=True) == r["blind"] and r["blind_ok"] == (
                c.grade(r["blind"]) == "ok"
            )
        for _, group in groupby(examples, key=lambda c: c.group):
            quad = list(group)
            assert len(quad) == 4
            base = quad[0]
            names = {name.split()[0] for name in base.names[:4]}
            assert len(names) == 2 and not sites.intersection(names)
            sites.update(names)
            assert (
                len({(c.request().split("\n", 1)[1], c.bodies, c.retry) for c in quad})
                == 1
            )
            assert len({c.expected() for c in quad}) == 4
            assert len({tuple(solve(c, blind=True)) for c in quad}) == 1
            assert sum(c.grade(solve(c, blind=True)) == "ok" for c in quad) == 1
            assert {c.key for c in quad} == set("ABCD")
        assert Counter(
            c.bodies[READ.index(c.key)] for c in examples if c.kind == "link"
        ) == {
            "转I": n // 2,
            "转J": n // 2,
        }


def test_chain_and_citation_boundaries():
    for c in tasks("test"):
        path = solve(c)
        assert c.grade(path + ["A"]) == "after_stop"
        assert c.grade([path[-1]]) == "unverified"
        assert c.grade(["B"] * 5) == "budget"
        assert c.grade([]) == "no_stop"
        for i in (1, 2, 3):
            alt = solve(c, [wrong(c, i)])
            assert c.grade(alt) == "ok"
        if c.kind == "timeout":
            assert c.grade([c.key, "F"]) == "timeout"
            assert c.grade([c.key, c.expected()]) == "timeout"
            assert c.observe(path)[0][1] == "超时"
        if c.kind == "link":
            a, b, end = path
            assert c.grade([b, a, end]) == "no_followup"
            assert c.grade([a, end]) == "no_followup"
            other = c.bodies[:4].index("区=" + end[-1]) + 1
            assert c.grade([READ[other - 1], a, b, f"E{other}{end[-1]}"]) == "citation"
        if c.kind in ("empty", "conflict", "locked"):
            assert [x for x in "FGH" if c.grade([c.key, x]) == "ok"] == [c.expected()]


def test_probe():
    cases_by_id = {c.uid: c for c in tasks("dev")}
    probes = read("v2/probe.jsonl")
    records = {(r["model"], r["uid"], r["stage"], r["extra"]): r for r in probes}
    assert len(records) == len(probes) == 1344
    for r in probes:
        c = cases_by_id[r["uid"]]
        assert next_action(c.request(), c.observe(r["history"]))[0] == r["rule"]
        assert r["top"] == FIELDS[0][r["p"].index(max(r["p"]))]
        assert r["correct_p"] == r["p"][FIELDS[0].index(r["rule"])]
        group = [
            records[r["model"], c.uid, r["stage"], m]
            for m in ("preview", "mask", "reverse")
        ]
        assert len({x["n"] for x in group}) == 1
        assert all(t["history"] == r["history"] for t in group)


def check_sample(trace, uid, seed, path, skip):
    assert [(t["turn"], t["field"], t["token"]) for t in trace] == [
        (i, j, v) for i, a in enumerate(path) if i >= skip for j, v in enumerate(a)
    ]
    for t in trace:
        i, j = t["turn"], t["field"]
        p = t["p"]
        assert len(p) == len(FIELDS[j]) and abs(sum(p) - 1) < 1e-6
        u = random.Random(f"{seed}.{uid}.{i}.{j}").random()
        k = FIELDS[j].index(t["token"])
        assert sum(p[:k]) <= u <= sum(p[: k + 1])


def test_updates():
    train = {c.uid: c for c in tasks("train")}
    for arm in ("warm", *ARMS, *NEW):
        for seed in (123,) if arm == "warm" else SEEDS:
            name = "warm" if arm == "warm" else f"{arm}-{seed}"
            ver = "v3" if arm in NEW else "v2"
            cfg = json.loads((OUT / ver / name / "summary.json").read_text())
            history = read(f"{ver}/{name}/steps.jsonl")
            assert cfg["updates"] == len(history) == (60 if arm == "warm" else 24)
            ids = list(train)
            random.Random(seed).shuffle(ids)
            if arm != "warm":
                assert cfg["initial"] == data("warm/summary.json")["adapter"]
            for i, r in enumerate(history):
                assert r["step"] == r["before"] == i == r["after"] - 1 and r["norm"] > 0
                assert r["sample_version"] == (
                    None if arm in ("warm", "repair") else 0 if arm == "fixed" else i
                )
                assert r["ids"] == ids[4 * i : 4 * i + 4]
                expected = []
                for b, uid in enumerate(r["ids"]):
                    c = train[uid]
                    start = (
                        []
                        if arm in ("warm", "natural")
                        or b < 2
                        or (arm == "dose10" and (2 * i + b - 2) % 5 != 0)
                        else [wrong(c, 1 + (i + b - 2) % 3)]
                    )
                    seq = r["actions"][b]
                    assert r["starts"][b] == seq[: len(start)] == start
                    if arm in ("warm", "repair"):
                        assert seq == solve(c, start)
                    else:
                        check_sample(r["samples"][b], uid, seed + i, seq, len(start))
                    for turn in range(len(start), len(seq)):
                        guide = next_action(c.request(), c.observe(seq[:turn]))
                        for j, v in enumerate(seq[turn]):
                            rule = (
                                FIELDS[j].index(guide[j])
                                if j < len(guide) and guide[:j] == seq[turn][:j]
                                else -1
                            )
                            active = arm in ("raw", "preview") or (
                                rule >= 0 and (not j or arm != "decision")
                            )
                            expected.append(
                                [b, turn, j, FIELDS[j].index(v), rule, int(active)]
                            )
                assert [k[:3] + k[4:] for k in r["positions"]] == expected
                losses = []
                for pos, (_, turn, j, idx, rule, mask) in enumerate(expected):
                    q = r["student"][pos]
                    assert abs(sum(q) - 1) < 1e-5 and not any(q[len(FIELDS[j]) :])
                    if arm in ("warm", "repair"):
                        losses.append(-math.log(q[idx]))
                        continue
                    if arm == "rule_ce":
                        if mask:
                            losses.append(-math.log(q[rule]))
                        continue
                    if arm == "uniform":
                        for x in r["raw"][pos][: len(FIELDS[j])]:
                            assert abs(x - 1 / len(FIELDS[j])) < 1e-6
                    if arm == "preview":
                        assert r["teacher_offset"][pos] > r["positions"][pos][3]
                    p = r["teacher"][pos]
                    mass = cfg["guide_mass"] if rule >= 0 else 0
                    assert all(
                        abs(y - ((1 - mass) * x + mass * (k == rule))) < 5e-6
                        for k, (x, y) in enumerate(zip(r["raw"][pos], p, strict=True))
                    )
                    if arm == "forward":
                        q, p = p, q
                    if mask:
                        losses.append(
                            sum(
                                x * math.log(x / y)
                                for x, y in zip(q, p, strict=True)
                                if x
                            )
                        )
                assert abs(mean(losses) - r["loss"]) < 5e-6


def test_paired_outcomes():
    assert data("summary.json") == summary()
    for f in (OUT / "v2").glob("*/summary.json"):
        for split in ("dev", "test"):
            group = {c.uid: c for c in tasks(split)}
            rows = read(f.parent.relative_to(OUT) / f"{split}.jsonl")
            assert len(rows) == (48 if split == "dev" else 720)
            for r in rows:
                c = group[r["uid"]]
                seq = r["actions"]
                assert c.grade(seq) == r["reason"]
                it = iter(seq[:-1])
                ref = solve(c)
                passed = seq[-1] == ref[-1] and all(a in it for a in ref[:-1])
                assert passed == (r["reason"] == "ok")
                check_sample(
                    r["tokens"], c.uid, r["seed"], seq, int(r["mode"] != "natural")
                )


def test_routes():
    new = fresh()
    assert json.loads(json.dumps([c.record() for c in new])) == read(
        "v2/routes/requests.jsonl"
    )
    original_sites = {
        d.site
        for s in ("train", "dev", "test", "new")
        for c in cases(s)
        for d in c.docs
    }
    sites = {d.site for c in new for d in c.docs}
    assert len(sites) == 120 and sites.isdisjoint(original_sites)
    for split in ("dev", "test", "fresh"):
        group = {c.uid: c for c in (new if split == "fresh" else cases(split))}
        assert replay(split) == data(f"routes/{split}.json")
        observed = read(f"v2/routes/{split}.jsonl")
        assert len(observed) == len(group) * (6 if split == "fresh" else 3)
        for r in observed:
            c = group[r["uid"]]
            assert (
                grade(c.clean() if r["mode"] == "lookup" else c, r["actions"])
                == r["reason"]
            )
        for c in group.values():
            if c.target not in c.initial():
                assert not keep(c, ["D"])
            assert keep(c, ["ABC"[c.target - 1], "D"]) == (
                c.docs[c.target - 1].code == "缺失"
            )
    for split in ("test", "fresh"):
        assert all(x["loss"] == 0 for x in replay(split) if x["protect"])


def test_repeat_timing():
    design = data("timing/design.json")
    for i, order in enumerate(design["orders"]):
        for d in order:
            path = f"timing/r{i}/week40"
            steps = read(f"v2/{path}/q{d}.jsonl")
            check = data(f"{path}/resume{d}.json")
            assert check["same"] and check["max_error"] == 0
            assert (
                check["sample"] == steps[8]["actions"] and len(steps) == design["steps"]
            )
            assert all(r["lag"] == min(d, j) for j, r in enumerate(steps))


def test_order_and_pointers():
    from dataclasses import replace

    old = {c.uid: c for split in ("dev", "test") for c in cases(split)}
    new = {c.uid: c for c in tasks("test")}
    for f, n in (("order", 162), ("pointers", 108)):
        rows = read(f"v2/{f}.jsonl")
        assert len(rows) == n
        for row in rows:
            a, b = row["original"], row["flipped"]
            assert (a["uid"], a["seed"]) == (b["uid"], b["seed"])
            if f == "order":
                c = old[a["uid"]]
                assert (
                    c.kind == "conflict" and a["tokens"][0]["n"] == b["tokens"][0]["n"]
                )
                assert all(grade(c, r["actions"]) == r["reason"] for r in (a, b))
            else:
                c = new[a["uid"]]
                assert c.kind == "link" and a["actions"][0] == b["actions"][0] == c.key
                bodies = list(c.bodies)
                idx = READ.index(c.key)
                bodies[idx] = {"转I": "转J", "转J": "转I"}[bodies[idx]]
                assert c.grade(a["actions"]) == a["reason"]
                assert (
                    replace(c, bodies=tuple(bodies)).grade(b["actions"]) == b["reason"]
                )


def test_recovery_keeps_wrong_prefix():
    old = {(r["uid"], r["mode"], r["seed"]): r for r in read("v2/warm/test.jsonl")}
    new = read("v2/recover.jsonl")
    cs = {c.uid: c for c in tasks("test")}
    assert len(new) == len(old) == 720
    for r in new:
        base = old.pop((r["uid"], r["mode"], r["seed"]))
        c = cs[r["uid"]]
        a = r["actions"]
        assert a[0] == base["actions"][0]
        if a[0] in tuple(READ) and a[0] != c.key:
            assert r["forced_recovery"] == a[1] == c.key
            assert all(t["turn"] != 1 for t in r["tokens"])
        else:
            assert "forced_recovery" not in r and a == base["actions"]
        assert c.grade(a) == r["reason"]


def test_incremental_scoring():
    for name in ("cache", "cache-fp32"):
        rows = data(name + ".json")
        assert [r["field"] for r in rows] == [0, 1, 2]
        for row in rows:
            assert row["n"] > 0 and 0 <= row["mean_max"] <= row["maximum"] <= 1
            if name == "cache-fp32":
                assert row["top_changes"] == 0 and row["maximum"] < 0.00003


def test_replay_data():
    page = (OUT.parent / "demo/index.html").read_text()
    payload = json.loads(page.split("const data=", 1)[1].split(", el=id=>", 1)[0])
    assert len(payload["paired"]) == 72 and len(payload["tasks"]) == 60
    audit = json.loads((OUT / "v3/audit.json").read_text())
    assert payload["probe"] == audit["probe"]["wrong"]["teacher"]
    assert payload["teacher_delta"] == [-2, 0, 28]
    preview = payload["probe"]["preview"]
    assert (preview["restricted_gains"], preview["restricted_losses"]) == (26, 30)
    assert len(payload["rotated"]) == 144
    assert all(len(group) == 13 for group in payload["rotated"].values())
    test = {c.uid: c for c in tasks("test")}
    for mode in ("joint", "label", "display", "redirect"):
        assert payload["totals"][mode] == audit["positions"][mode]
        for r in read(f"v3/{mode}.jsonl"):
            group = payload["rotated"][f"{r['uid']}/{r['seed']}"]
            task = rotate(test[r["uid"]], r["shift"], mode)
            assert group[mode + str(r["shift"])] == dict(
                directory=task.request().splitlines()[1],
                actions=r["actions"],
                proposed=r.get("proposed"),
                target=task.key,
                expected=task.expected(),
                reason=task.grade(r["actions"]),
            )
    for c, d in zip(tasks("test"), payload["paired"], strict=True):
        assert d["id"] == c.uid and d["directory"] == c.request().splitlines()[1]
        assert len(d["choices"]) == 5
        for mode, group in d["choices"].items():
            assert len(group) == 13
            for row in group.values():
                assert row["why"] == c.grade(row["seq"])
                assert row["tools"] == [list(x) for x in c.observe(row["seq"])]
                if mode != "natural":
                    assert row["seq"][0] == (
                        c.key if mode == "right" else wrong(c, int(mode[-1]))
                    )
    for c, d in zip(cases("dev"), payload["tasks"], strict=True):
        assert d["id"] == c.uid and len(d["choices"]) == 13
        for label, r in d["choices"].items():
            used = (
                c.clean()
                if label == "替换初检"
                or (label == "目录补检" and c.target not in c.initial())
                else c
            )
            assert used.initial() == r["seen"] and grade(used, r["seq"]) == r["why"]


def test_counterfactuals():
    for c in tasks("test"):
        for n in range(4):
            for mode in ("joint", "label", "display"):
                t = rotate(c, n, mode)
                assert t.question == c.question and t.kind == c.kind
                assert t.key == (c.key if mode == "display" else wrong(c, n))
                assert t.names[READ.index(t.key)] == c.names[READ.index(c.key)]
                assert dict(zip(t.names, t.bodies)) == dict(zip(c.names, c.bodies))
                entries = t.request().splitlines()[1].split(" | ")
                j = (READ.index(c.key) + (0 if mode == "label" else n)) % 4
                assert entries[j] == t.key + " " + c.names[READ.index(c.key)]
                assert t.grade(solve(t)) == "ok"
    audit = analyze()
    assert audit == json.loads((OUT / "v3/audit.json").read_text())
    assert audit["positions"]["same_as_right"] == 10
    assert audit["positions"]["rule_recover"] == 216
    assert all(
        x["forced"] == 10 for x in audit["training"]["metrics"]["dose10"]["seeds"]
    )
