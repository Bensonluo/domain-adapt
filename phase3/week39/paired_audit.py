"""Cross-check saved v2 and v3 trajectories without loading any weights."""

from collections import Counter, defaultdict
from statistics import mean
from study import read, write, SEEDS
from week35.registry import tasks, READ, FIELDS, solve, wrong, next_action
from week37.counterfactual import rotate
from week38.results import ARMS, TEST, collect, bootstrap, number, profile

NEW = ("rule_ce", "uniform", "dose10")


def slice_metrics(pairs):
    runs = list(pairs)
    return dict(
        n=len(runs),
        success=sum(map(number, runs)),
        reads=sum(sum(a in tuple(READ) for a in r["actions"][:4]) for r in runs),
        stops=sum(r["actions"][0] not in tuple(READ) for r in runs),
        first=sum(r["actions"][0] == r.get("key", TEST[r["uid"]].key) for r in runs),
        reasons=dict(Counter(r["reason"] for r in runs)),
    )


def positions(warm):
    base = {k: r for k, r in warm.items() if k[1] == "natural"}
    result = {}
    for mode in ("joint", "label", "display", "redirect"):
        shifts = defaultdict(dict)
        for row in read(f"v3/{mode}.jsonl"):
            uid, n = row["uid"], row["shift"]
            k = (uid, row["mode"], row["seed"])
            c = rotate(TEST[uid], n, mode)
            assert (
                k not in shifts[n]
                and c.key == row["key"]
                and c.expected() == row["expected"]
            )
            assert (
                c.grade(solve(c)) == "ok" and c.grade(row["actions"]) == row["reason"]
            )
            if mode == "redirect":
                assert row["tokens"][0]["token"] == base[k]["actions"][0]
                proposed = row.get("proposed")
                if proposed:
                    assert proposed in tuple(READ) and proposed != c.key
                    assert row["actions"][0] == next_action(c.request(), [])
            shifts[n][k] = row
        assert set(shifts) == ({0} if mode == "redirect" else set(range(4)))
        if mode == "redirect":
            redirected = shifts[0]
        result[mode] = []
        for n, d in sorted(shifts.items()):
            assert d.keys() == base.keys()
            if n == 0 and mode != "redirect":
                assert all(d[k]["actions"] == base[k]["actions"] for k in base)
            result[mode].append(
                dict(
                    shift=n,
                    **slice_metrics(d.values()),
                    by_kind={
                        t: slice_metrics(r for r in d.values() if r["kind"] == t)
                        for t in sorted({r["kind"] for r in d.values()})
                    },
                    change=bootstrap(
                        dict.fromkeys(SEEDS, base), dict.fromkeys(SEEDS, d), "natural"
                    ),
                    gains=sum(number(d[k]) > number(base[k]) for k in base),
                    losses=sum(number(d[k]) < number(base[k]) for k in base),
                )
            )
    routes = {
        "before": base,
        "redirect": redirected,
        "recover": {
            (r["uid"], "natural", r["seed"]): r
            for r in read("v2/recover.jsonl")
            if r["mode"] == "natural"
        },
        "right": {k: warm[k[0], "right", k[2]] for k in base},
    }

    def group(k):
        first = base[k]["actions"][0]
        return (
            "correct"
            if first == TEST[k[0]].key
            else "wrong"
            if first in tuple(READ)
            else "stopped"
        )

    result["routes"] = {
        a: {
            g: slice_metrics(d[k] for k in base if group(k) == g)
            for g in ("correct", "wrong", "stopped")
        }
        for a, d in routes.items()
    }
    result["wrong_pairs"] = dict(
        Counter(
            TEST[k[0]].key + ">" + base[k]["actions"][0]
            for k in base
            if group(k) == "wrong"
        )
    )
    result["same_as_right"] = sum(
        routes["right"][k]["actions"] == routes["redirect"][k]["actions"]
        for k in base
        if group(k) == "wrong"
    )
    result["rule_recover"] = sum(
        c.grade(solve(c, [wrong(c, n)])) == "ok"
        for c in TEST.values()
        for n in (1, 2, 3)
    )
    return result


def probe():
    old = read("v2/probe.jsonl")
    new = read("v3/probe.jsonl")
    dev = {c.uid: c for c in tasks("dev")}
    original = {
        (r["uid"], r["model"], r["extra"]): r for r in old if r["stage"] == "wrong"
    }
    assert (
        len(new)
        == len({(r["uid"], r["model"], r["shift"], r["extra"]) for r in new})
        == 1152
    )
    for r in new:
        c = dev[r["uid"]]
        assert r["history"] == [wrong(c, r["shift"])] and c.key == r["rule"]
        assert r["shift"] in (1, 2, 3) and r["stage"] == "wrong"
        assert r["correct_p"] == r["p"][FIELDS[0].index(c.key)]
        assert r["top"] == FIELDS[0][r["p"].index(max(r["p"]))]
        if r["shift"] == 1:
            ref = original[c.uid, r["model"], r["extra"]]
            assert ref["top"] == r["top"] and ref["p"] == r["p"]

    def best(r):
        return max(
            (a for a in "ABCD" if a not in r["history"]),
            key=lambda a: r["p"][READ.index(a)],
        )

    def measure(rows):
        return dict(
            n=len(rows),
            correct=sum(r["top"] == r["rule"] for r in rows),
            reads=sum(r["top"] in tuple(READ) for r in rows),
            correct_p=round(mean(r["correct_p"] for r in rows), 5),
            restricted=sum(best(r) == r["rule"] for r in rows),
        )

    wrongs = {}
    for name in ("warm", "teacher"):
        wrongs[name] = {}
        baseline = {
            (r["uid"], r["shift"]): r
            for r in new if r["model"] == name and r["extra"] == "none"
        }
        assert len(baseline) == 144
        for extra in ("none", "preview", "mask", "reverse"):
            rows = [r for r in new if r["model"] == name and r["extra"] == extra]
            assert len(rows) == len(baseline)
            changes = Counter()
            for row in rows:
                old_row = baseline[row["uid"], row["shift"]]
                delta = int(best(row) == row["rule"]) - int(best(old_row) == row["rule"])
                changes[delta] += 1
            wrongs[name][extra] = dict(
                **measure(rows),
                restricted_gains=changes[1], restricted_losses=changes[-1],
                offsets=[
                    measure([r for r in rows if r["shift"] == i]) for i in (1, 2, 3)
                ],
            )
    right = {}
    for extra in ("none", "preview", "mask", "reverse"):
        rows = [
            r
            for r in old
            if r["model"] == "teacher" and r["stage"] == "right" and r["extra"] == extra
        ]
        right[extra] = dict(
            reads=sum(r["top"] in tuple(READ) for r in rows),
            by_action={
                k: [
                    sum(r["top"] == r["rule"] for r in rows if r["rule"] in a),
                    sum(r["rule"] in a for r in rows),
                ]
                for k, a in dict(
                    retry="ABCD", follow="IJ", enter="E", state="FGH"
                ).items()
            },
        )
    return dict(wrong=wrongs, right=right)


def training(warm):
    arms = {"warm": dict.fromkeys(SEEDS, warm)}
    metrics = {}
    for arm in (*ARMS, *NEW):
        arms[arm] = {}
        coverage = Counter()
        seed_metrics = []
        for seed in SEEDS:
            name = f"{arm}-{seed}"
            ver = "v3" if arm in NEW else "v2"
            log = collect(name, ver)
            arms[arm][seed] = log
            steps = read(f"{ver}/{name}/steps.jsonl")
            coverage.update(
                j
                for r in steps
                for _, _, j, _, _, _, active in r["positions"]
                if active
            )
            stats = profile(log)
            seed_metrics.append(
                dict(
                    natural=stats["natural"]["ok"],
                    wrong=stats["wrong"]["ok"],
                    right=stats["right"]["ok"],
                    revisit=stats["wrong"]["reread"],
                    forced=sum(bool(h) for r in steps for h in r["starts"]),
                )
            )
        metrics[arm] = dict(active=[coverage[i] for i in range(3)], seeds=seed_metrics)
    comparisons = {}
    for a, b in [
        ("rule_ce", "forward"),
        ("uniform", "online"),
        ("natural", "dose10"),
        ("dose10", "online"),
        ("warm", "dose10"),
        ("warm", "rule_ce"),
        ("warm", "uniform"),
    ]:
        comparisons[f"{b} minus {a}"] = {
            m: bootstrap(arms[a], arms[b], m) for m in ("natural", "wrong", "right")
        }
    return dict(metrics=metrics, comparisons=comparisons)


def analyze():
    warm = collect("warm")
    return dict(positions=positions(warm), probe=probe(), training=training(warm))


if __name__ == "__main__":
    write("v3/audit.json", analyze())
