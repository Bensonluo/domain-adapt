"""Re-evaluate stored trajectories independently of model inference."""

import json
import math
from collections import Counter

import pytest
from adaptstack.agent.task import (
    ALPHABETS,
    expert,
    grade,
    verify_record,
)
from analysis import compare, keyed, profiles, recompute_kl, replay, score, training
from study import OUT, SEEDS, cases, read
from week35.examples import examples


def test_cases():
    sites = set()
    for name, n in [("train", 200), ("dev", 60), ("test", 100), ("new", 36)]:
        items = cases(name)
        assert len(items) == n
        assert all(
            json.loads(json.dumps(c.record())) == r
            for c, r in zip(items, read(f"week35/{name}.jsonl"), strict=True)
        )
        for c in items:
            assert c.uid not in c.request()
            assert grade(c, expert(c)) == "ok"
            assert c.fetch(4) == "参数错误"
            assert len({d.site for d in c.docs}) == 2
            assert not sites.intersection(d.site for d in c.docs)
            sites.update(d.site for d in c.docs)
            assert all((c.fetch(i) in c.request()) == (i in c.initial()) for i in (1, 2, 3))


def test_score_paths():
    assert examples() == read("week35/examples.jsonl")
    assert [e["reason"] for e in examples()] == [
        "ok",
        "ok",
        "citation",
        "unverified",
        "unverified",
        "argument",
        "unverified",
        "ok",
        "budget",
    ]
    c = cases("dev")[28]
    assert grade(c, ["C", "D", "E3X"]) == "after_stop"
    assert grade(c, ["C", "E3Y"]) == "value"
    assert grade(c, ["C"] * 6 + ["E3X"]) == "ok"
    assert grade(c, ["C"] * 7 + ["E3X"]) == "budget"
    assert grade(c, []) == "no_stop"


def independent(c, actions):
    target = next(
        (i, d) for i, d in enumerate(c.docs, 1) if d.site == c.site and d.version == c.version
    )
    slot, doc = target
    if not actions or len(actions) > 7:
        return False
    for action in actions[:-1]:
        if action not in ("A", "B", "C"):
            return False
    if slot not in c.initial() and "ABC"[slot - 1] not in actions[:-1]:
        return False
    return actions[-1] == ("D" if doc.code == "缺失" else "E" + str(slot) + doc.code)


def verify(c, r, trace=True):
    assert grade(c, r["actions"]) == r["reason"]
    assert independent(c, r["actions"]) == (r["reason"] == "ok")
    if not trace:
        return
    for k, v in verify_record(c, r["actions"]).items():
        assert r[k] == v
    assert "".join(t["token"] for t in r["tokens"]) == "".join(r["actions"])
    for t in r["tokens"]:
        assert math.isclose(sum(t["p"]), 1, abs_tol=1e-6)
        assert min(t["p"]) >= 0 and len(t["p"]) == len(ALPHABETS[t["field"]])
        assert r["actions"][t["turn"]][t["field"]] == t["token"]


DEV = {c.uid: c for c in cases("dev")}


@pytest.mark.parametrize("arm", ["base", "sft", "opd", "teacher"])
def test_baseline(arm):
    rows = read(f"week36/{arm}.jsonl")
    assert set(keyed(rows)) == {(k, s) for k in DEV for s in SEEDS}
    for r in rows:
        verify(DEV[r["uid"]], r)
    assert score(rows) == json.loads((OUT / "week36/summary.json").read_text())[arm]


def test_malformed_pairs():
    rows = read("week36/sft.jsonl")
    with pytest.raises(ValueError):
        keyed(rows + rows[:1])
    with pytest.raises(ValueError):
        compare(rows, rows[:-1])
    with pytest.raises(ValueError):
        score(rows[1:])
    assert compare(rows, rows[::-1])["gain"] == 0


def test_replay():
    src = keyed(read("week36/sft.jsonl"))
    rows = read("week37/replay.jsonl")
    assert len(rows) == 900
    for r in rows:
        c = DEV[r["uid"]]
        mode = r["intervention"]
        verify(c.clean() if mode == "lookup" else c, r, False)
        if mode == "control":
            assert src[r["uid"], r["seed"]]["actions"] == r["actions"]
        if mode in ("action", "placebo"):
            assert (r["actions"][0] == "ABC"[c.target - 1]) == (mode == "action")
            assert all(t["turn"] >= 1 for t in r["tokens"])
    assert replay() == json.loads((OUT / "week37/summary.json").read_text())
    for r in read("week37/judge.jsonl"):
        assert r["rule"] == (src[r["uid"], r["seed"]]["reason"] == "ok")


def test_masks_and_kl():
    train = {c.uid: c for c in cases("train")}
    groups = list(OUT.glob("week3[89]/*/steps.jsonl"))
    assert len(groups) == 30
    summary = json.loads((OUT / "week39/comparisons.json").read_text())
    for f in groups:
        config = json.loads((f.parent / "summary.json").read_text())
        arm = config["arm"]
        records = read(f.relative_to(OUT))
        assert len(records) == config["steps"]
        seen = set()
        for step, r in enumerate(records):
            assert r["sample_version"] == step == r["step"] and r["update_version"] == step + 1
            assert len(r["ids"]) == config["bs"] and not seen.intersection(r["ids"])
            seen.update(r["ids"])
            assert seen <= train.keys()
            keys = [
                [b, i, j]
                for b, a in enumerate(r["actions"])
                for i, s in enumerate(a)
                for j in range(len(s))
            ]
            assert keys == r["positions"]
            assert [int(j == 0 or arm != "gate") for b, i, j in keys] == r["active"]
            assert [ALPHABETS[j].index(r["actions"][b][i][j]) for b, i, j in keys] == r["targets"]
            if arm == "demo":
                assert [expert(train[k]) for k in r["ids"]] == r["actions"]
                continue
            assert [t["n"] - 1 for ts in r["traces"] for t in ts] == r["offset"]
            assert len(r["teacher"]) == len(keys)
            assert all(
                (p > q if config["extra"] else p == q)
                for p, q in zip(r["teacher_offset"], r["offset"], strict=True)
            )
            if "student" in r:
                assert abs(recompute_kl(r) - r["loss"]) < 5e-6
        rows = read(f.parent.relative_to(OUT) / "dev.jsonl")
        assert len(rows) == (180 if arm == "demo" else 60)
        for row in rows:
            verify(DEV[row["uid"]], row)
        assert Counter(r["reason"] for r in rows) == config["reasons"]
        if arm != "demo":
            base = (
                read("week39/frozen-fp32.jsonl")
                if config.get("fp32")
                else read("week38/demo-123/dev.jsonl")[:60]
            )
            assert {**profiles(rows, base), "train": training(records)} == summary[f.parent.name]


def test_held_out():
    test = cases("test")
    files = list(OUT.glob("week39/test-*.jsonl"))
    assert len(files) == 6
    for f in files:
        rows = read(f.relative_to(OUT))
        for c, r in zip(test, rows, strict=True):
            assert r["uid"] == c.uid
            verify(c, r)


def test_queue():
    for d in [0, 1, 3]:
        steps = read(f"week40/q{d}.jsonl")
        assert len(steps) == 16
        for i, r in enumerate(steps):
            assert r["lag"] == min(i, d) and r["sample_version"] == i - r["lag"]
            assert r["ids"] == [f"train-{i + 80:03}"]
            assert abs(recompute_kl(r) - r["loss"]) < 5e-6
        check = json.loads((OUT / f"week40/resume{d}.json").read_text())
        assert check["max_error"] < 1e-5 and check["sample"] == steps[8]["actions"]
        assert abs(steps[8]["loss"] - check["restored_loss"]) < 1e-5


def test_routes_and_regression():
    for split in ("dev", "test"):
        group = {c.uid: c for c in cases(split)}
        for name in ["small", "strong"]:
            rows = read(f"week41/{split}-{name}.jsonl")
            assert (
                len({(r["mode"], r["uid"]) for r in rows})
                == len(rows)
                == len(group) * (3 if name == "small" else 1)
            )
            for r in rows:
                c = group[r["uid"]]
                verify(c.clean() if r["mode"] == "lookup" else c, r)
    for name in ("new", "dev"):
        rows = read(f"week42/{name}.jsonl")
        for c, r in zip(cases(name), rows, strict=True):
            assert c.uid == r["uid"] and r["trigger"] == (c.target not in c.initial())
            verify(c, r["before"])
            verify(c.clean() if r["trigger"] else c, r["after"])
            if not r["trigger"]:
                assert r["before"] == r["after"]


def test_denied_reads():
    from adaptstack.agent.task import visible

    c = DEV["dev-028"]
    assert visible(c, ["A"] * 6 + ["C"]) == {1}
    assert visible(c, ["D", "C"]) == set()


def test_frozen_prefixes():
    from week39.paired import effects, audit

    pairs = read("week37/warm-pairs.jsonl")
    source = keyed(read("week38/demo-123/dev.jsonl"))
    assert len(pairs) == 50
    for a, b in zip(pairs[::2], pairs[1::2], strict=True):
        assert a["uid"] == b["uid"] and a["match"] == "original" and b["match"] == "corrected"
        c = DEV[a["uid"]]
        assert a["actions"] == source[c.uid, 123]["actions"]
        assert a["actions"][0] in ("A", "B", "C") and c.target not in c.initial()
        assert b["actions"][0] == "ABC"[c.target - 1] != a["actions"][0]
        verify(c, a, False)
        verify(c, b, False)
    for name in ("small", "base", "strong"):
        rows = read(f"week39/{name}-fixed.jsonl")
        assert len(rows) == len({(r["uid"], r["extra"]) for r in rows}) == 120
        assert all(len(r["p"]) == 5 and abs(sum(r["p"]) - 1) < 1e-5 for r in rows)
    assert effects() == read("week39/disagreements.jsonl")
    assert audit() == json.loads((OUT / "week39/updates.json").read_text())
    assert all(
        not r["updated"] and abs(r["loss"]) < 1e-6 and r["norm"] < 1e-6
        for r in json.loads((OUT / "week39/identity.json").read_text())
    )


@pytest.mark.parametrize("folder", ["week40", "isolated/week40"])
def test_checkpoints(folder):
    import numpy as np

    all_runs = {d: read(f"{folder}/q{d}.jsonl") for d in [0, 1, 3]}
    limit = min(g[-1]["elapsed"] for g in all_runs.values())
    for d, g in all_runs.items():
        check = json.loads((OUT / f"{folder}/resume{d}.json").read_text())
        assert check["same"] and check["max_error"] < 1e-5
        assert check["restored_loss"] == pytest.approx(g[8]["loss"], abs=1e-5)
        assert check["p95"] == pytest.approx(np.percentile([s["wall_s"] for s in g], 95))
        assert len(g) == 16
        for i, (a, b) in enumerate(zip(g, read(f"week40/q{d}.jsonl"), strict=True)):
            assert (a["actions"], a["loss"]) == (b["actions"], b["loss"])
            assert a["sample_version"] == i - min(i, d) and a["lag"] == min(i, d)
            assert a["loss"] == pytest.approx(recompute_kl(a), abs=5e-6)
        for k in {sum(s["elapsed"] <= limit for s in g), 16}:
            rows = read(f"{folder}/q{d}-{k}.jsonl")
            assert len(rows) == len(keyed(rows)) == 60
            for r in rows:
                verify(DEV[r["uid"]], r)


def test_route_selection():
    from week41.routes import route, metrics

    dev = json.loads((OUT / "week41/dev.json").read_text())
    for r in dev["curves"] + json.loads((OUT / "week41/test.json").read_text()):
        split = "test" if r["n"] == 100 else "dev"
        paths = route(split, r["policy"], r["threshold"])
        assert dict(policy=r["policy"], threshold=r["threshold"], **metrics(paths)) == r
        if split == "test":
            assert paths == read(f"week41/test-{r['policy']}-routes.jsonl")
            assert r["threshold"] == dev["selected"]["threshold"]
    serial = read("week41/serial.jsonl")
    assert len(serial) == len({(r["uid"], r["policy"]) for r in serial}) == 300
    for m in ("small", "strong", "retry"):
        byid = {r["uid"]: r for r in route("test", m, 0)}
        times = {r["uid"]: r for r in serial if r["policy"] == m}
        assert times.keys() == byid.keys()
        assert all(
            times[k]["actions"] == x["actions"] and times[k]["elapsed"] > 0 for k, x in byid.items()
        )


def test_guard():
    from dataclasses import replace
    from week42.direct import directory_guard
    from week42.rotation import summary

    new = {c.uid: c for c in cases("new")}
    for part in ["dev", "new"]:
        for c, r, g in zip(
            cases(part),
            read(f"week42/{part}.jsonl"),
            read(f"week42/guard-{part}.jsonl"),
            strict=True,
        ):
            assert r["uid"] == g["uid"] == c.uid and g["before"] == r["before"]["reason"]
            first = r["before"]["actions"][0]
            assert first == g["original"]
            verify(c, g["after"])
            assert g["intervention"] == (first != g["after"]["actions"][0])
            assert directory_guard(c, [], first) == g["after"]["actions"][0]
            if not g["intervention"]:
                assert g["after"] == r["before"]
    rows = read("week42/rotation.jsonl")
    assert len(rows) == len({(r["uid"], r["shift"], r["seed"]) for r in rows}) == 324
    for r in rows:
        c = new[r["uid"]]
        i = r["shift"]
        c = replace(c, docs=c.docs[i:] + c.docs[:i])
        a, b = r["before"], r["after"]
        for x in (a, b):
            assert x["uid"] == r["uid"] and x["seed"] == r["seed"]
            verify(c, x)
        assert a["tokens"][0]["p"] == b["tokens"][0]["p"]
        assert directory_guard(c, [], a["actions"][0]) == b["actions"][0]
        if a["actions"][0] != b["actions"][0]:
            assert c.target not in c.initial() and b["actions"][0] == "ABC"[c.target - 1]
    assert summary(rows) == json.loads((OUT / "week42/summary.json").read_text())
    c = DEV["dev-028"]
    assert directory_guard(c, ["A"], "B") == "B"
    assert directory_guard(c, [], "D") == "D"
    assert directory_guard(replace(c, docs=(c.docs[2], c.docs[1], c.docs[2])), [], "B") == "B"


def test_notebooks():
    files = list((OUT.parent / "notebooks").glob("*.ipynb"))
    assert len(files) == 3
    for file in files:
        cells = [c for c in json.loads(file.read_text())["cells"] if c["cell_type"] == "code"]
        assert [c["execution_count"] for c in cells] == list(range(1, len(cells) + 1))
        assert len(cells) >= 4 and all(c["outputs"] for c in cells[1:])
        assert all(o["output_type"] != "error" for c in cells for o in c["outputs"])


def test_rule_with_public_inputs():
    from week42.direct import by_metadata, rule_baseline

    rows = rule_baseline()
    assert rows == read("week42/rule.jsonl")
    for c, r in zip(cases("test"), rows, strict=True):
        calls = []

        def fetch(i):
            calls.append(i)
            return c.fetch(i)

        path = by_metadata(
            c.site,
            c.version,
            [(d.site, d.version) for d in c.docs],
            {i: c.fetch(i) for i in c.initial()},
            fetch,
        )
        assert path == r["actions"] and r["reason"] == "ok"
        assert calls == ([] if c.target in c.initial() else [c.target])
        assert r["calls"] == 1 + len(calls)
    assert by_metadata("A", 4, [("A", 4)] * 2, {}, None) == []
    assert by_metadata("A", 4, [("A", 3)], {}, None) == []
    stale = "1号 A v3 归档区=X"
    assert by_metadata("A", 4, [("A", 4)], {1: stale}, None) == []
    assert by_metadata("A", 4, [("A", 4)], {}, lambda i: stale) == ["A"]
