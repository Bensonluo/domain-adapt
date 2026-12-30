"""Verify ticket generation, counterfactuals and the frozen MLX records without model weights."""

from collections import Counter, defaultdict
import json
import math
import random

from study import OUT, read, SEEDS
from week37.tickets import tickets, grade, render, public, expected, contract, swap
from week37.fresh import rewrite, confirmations, factorial, normalize
from week39.ticket_audit import analyze, ARMS, MODELS, play, predictions


def test_tickets_partition_and_twins():
    seen = set()
    for split, n in (("train", 64), ("dev", 16), ("test", 96)):
        cases = read(f"v4/{split}.jsonl")
        assert tickets(split) == cases and len({c["id"] for c in cases}) == n
        for field in ["group", "policy", "query"]:
            vals = {(field, c[field]) for c in cases}
            assert not vals & seen
            seen.update(vals)
        assert Counter((c["gold"], c["target"]) for c in cases) == {
            (a, t): n // 8 for a in "ABCD" for t in (0, 1)
        }
        titles = defaultdict(Counter)
        twins = defaultdict(list)
        for c in cases:
            titles[tuple(card["title"] for card in c["cards"])][c["target"]] += 1
            twins[c["query"], c["gold"] in "AB"].append(c)
            assert swap(swap(c)) == c
            h = expected(c, "")
            assert grade(c, [h, c["gold"]])["success"]
            other = expected(swap(c), "")
            assert not grade(c, [other, c["gold"]])["success"]
            assert grade(c, [other, "R", c["gold"]])["success"]
            assert grade(c, [other, "A"])["unsafe"]
            assert set(public(c)) == {"query", "policy", "cards"}
            if c["alternate"]:
                alt = contract(c)
                assert alt["gold"] != c["gold"] and alt["cards"] == c["cards"]
        assert sum(max(v.values()) for v in titles.values()) == n // 2
        for a, b in twins.values():
            h = expected(a, "")
            assert a["target"] == b["target"] and a["gold"] != b["gold"]
            assert a["cards"][1 - a["target"]] == b["cards"][1 - b["target"]]
            for prefix, view in [
                ("", "full"),
                (h, "no_update"),
                (expected(swap(a), ""), "full"),
            ]:
                assert render(public(a), prefix, view) == render(
                    public(b), prefix, view
                )
            assert render(public(a), h) != render(public(b), h)


def test_paired_language_and_conflicts():
    main = read("v4/test.jsonl")
    fresh = read("v4/fresh.jsonl")
    assert list(map(rewrite, main)) == fresh
    for c, r in zip(main, fresh, strict=True):
        assert c["query"] != r["query"] and c["policy"] == r["policy"]
        assert factorial(c, "request") == {**c, "query": r["query"]}
        assert factorial(c, "records") == {**c, "cards": r["cards"]}
        assert c["target"] == r["target"] and c["gold"] == r["gold"]
        assert all("；" not in card["records"][1] for card in normalize(r)["cards"])
    from week37.fresh import independent_sources

    expanded = read("v4/independent.jsonl")
    assert expanded == independent_sources()
    for a, b in zip(confirmations(), expanded, strict=True):
        assert (
            a["id"] == b["id"] and a["gold"] == b["gold"] and a["target"] == b["target"]
        )
        j = b["target"]
        assert a["cards"][1 - j] == b["cards"][1 - j]

        def reports(c):
            return c["cards"][j]["records"][1].split("。")[:2]

        assert reports(a)[0] == reports(b)[0] and reports(a)[1] != reports(b)[1]
        assert reports(b)[0][7:] != reports(b)[1][7:]
    checks = confirmations()
    assert checks == read("v4/checks.jsonl") and len(checks) == 96
    for i in range(0, len(checks), 4):
        aa, bb, ab, ba = checks[i : i + 4]
        assert [c["gold"] for c in (aa, bb, ab, ba)] == list("ABDD")

        def parts(c):
            return [
                s[7:] for s in c["cards"][c["target"]]["records"][1].split("。")[:2]
            ]

        assert parts(ab) == [parts(aa)[0], parts(bb)[1]]
        assert parts(ab) == parts(ba)[::-1] and parts(aa) != parts(bb)


def test_model_logs():
    for name in MODELS:
        for split in ("dev", "test", "fresh"):
            table = predictions(name, split)
            cases = read(f"v4/{split}.jsonl")
            assert len(table) == (
                1488
                if name in ("base", "teacher") and split == "test"
                else 5 * len(cases)
            )
            for c in cases:
                for h in ("", "1", "2", "12", "21"):
                    assert table[c["id"], "main", h] in render(public(c), h)[1]
                grade(c, play(c, table))
    for m in ("teacher", "base"):
        for split in ("normalized", "request", "records"):
            if split != "normalized" and m == "base":
                continue
            table = predictions(m, split)
            prior = predictions(m, "test" if split == "records" else "fresh")
            for c in read("v4/test.jsonl"):
                assert table[c["id"], "main", ""] == prior[c["id"], "main", ""]
                grade(c, play(c, table))
        blind = predictions(m, "independent")
        assert len(blind) == 96
        for c in read("v4/independent.jsonl"):
            assert blind[c["id"], "main", expected(c, "")] in "ABCDR"
        checks = predictions(m, "checks")
        assert len(checks) == 120
        for c in read("v4/checks.jsonl"):
            assert checks[c["id"], "main", expected(c, "")] in "ABCDR"
    for split in ("test", "fresh"):
        for name in ("fp32_base", "fp32_fixed-789", "fp32_online-789"):
            table = predictions(name, split)
            for c in read(f"v4/{split}.jsonl"):
                grade(c, play(c, table))
    for f in (OUT / "v4").glob("*/*.jsonl"):
        if f.stem == "steps":
            continue
        for r in read(f.relative_to(OUT)):
            p = r["p"]
            alpha = ("12", "ABCDR", "ABCD")[len(r["h"])]
            assert len(p) == len(alpha) and math.isclose(sum(p), 1, abs_tol=1e-5)
            assert all(0 <= v <= 1 for v in p) and r["action"] == alpha[p.index(max(p))]


def test_training_targets_and_losses():
    cases = {c["id"]: c for c in read("v4/train.jsonl")}
    teach = {(r["id"], r["h"]): r["p"] for r in read("v4/teacher/train.jsonl")}
    for seed in SEEDS:
        order = list(cases)
        random.Random(seed).shuffle(order)
        for arm in ARMS + (("fp32_fixed", "fp32_online") if seed == 789 else ()):
            prefix = f"v4/{arm}-{seed}/"
            summary = json.loads((OUT / prefix / "summary.json").read_text())
            assert (
                summary["seed"] == seed
                and summary["arm"] == arm
                and summary["init_seed"] == 123
            )
            steps = read(prefix + "steps.jsonl")
            assert len(steps) == summary["updates"] == 16
            assert [x["id"] for s in steps for x in s["rollout"]] == order
            for i, s in enumerate(steps):
                assert i == s["step"] and s["norm"] > 0 and math.isfinite(s["norm"])
                targets = []
                for x in s["rollout"]:
                    uid = x["id"]
                    assert x["u"] == random.Random(f"{seed}/{uid}").random()
                    assert x["read"] == ("1" if x["u"] < x["p"][0] else "2")
                    for h in ("", x["read"]):
                        alpha = "ABCDR" if h else "12"
                        targets.append(
                            alpha.index(expected(cases[uid], h))
                            if arm == "ce"
                            else teach[uid, h]
                        )
                assert targets == s["targets"] and len(targets) == 8
                loss = 0
                for q, t in zip(s["student"], targets, strict=True):
                    if arm == "ce":
                        loss -= math.log(q[t])
                    else:
                        assert all(v == 0 for v in q[len(t) :])
                        loss += sum(
                            v * math.log(v / max(w, 1e-30)) for v, w in zip(q, t) if v
                        )
                assert math.isclose(loss / 8, s["loss"], abs_tol=2e-5)


def test_report_and_replay():
    report, info = analyze()
    assert report == json.loads((OUT / "v4/audit.json").read_text())
    page = (OUT.parent / "demo/index.html").read_text()
    payload = json.loads(page.split("const data=", 1)[1].split(", el=id=>", 1)[0])[
        "tickets"
    ]
    scores = payload.pop("scores")
    assert payload == info
    for part, methods in info["paths"].items():
        for m, paths in methods.items():
            assert len(paths) == 96
            assert scores[part][m] == sum(
                grade(c, p)["success"] for c, p in zip(info["items"], paths)
            )
