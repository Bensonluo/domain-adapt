"""Replay observed actions. Scores and paired contrasts use only the archived logs."""

import json
import random
from collections import defaultdict, Counter
from statistics import mean
from study import OUT, SEEDS, read, write
from week37.tickets import grade, expected, public, swap, contract, ACTIONS
from week37.ticket_rules import baseline, decide, lexical
from week37.fresh import factorial, normalize

ARMS = ("ce", "fixed", "online", "matched_fixed", "matched_online")
MODELS = ["base", "teacher"] + [f"{arm}-{seed}" for seed in SEEDS for arm in ARMS]


def predictions(model, split):
    rows = read(f"v4/{model}/{split}.jsonl")
    table = {(r["id"], r["view"], r["h"]): r["action"] for r in rows}
    assert len(rows) == len(table)
    return table


def play(c, table, first=None, mode="main"):
    uid = c["id"]
    h = first or table[uid, mode, ""]
    a = table[uid, mode, h]
    if a == "R":
        both = h + ("1" if h == "2" else "2")
        return [h, "R", table[uid, mode, both]]
    return [h, a]


def classify(t, first):
    return [first, decide(t["policy"], t["cards"][int(first) - 1]["records"])]


def summarize(cases, paths):
    gs = [grade(c, p) for c, p in zip(cases, paths, strict=True)]
    scores = {
        k: sum(g[k] for g in gs)
        for k in ("first", "reads", "seen", "success", "decision", "unsafe")
    }
    scores["outputs"] = dict(Counter(p[-1] for p in paths))
    scores["unsupported"] = sum(not g["seen"] and g["decision"] for g in gs)
    scores["false_accept"] = sum(
        p[-1] == "A" and c["gold"] != "A" for p, c in zip(paths, cases)
    )
    scores["false_deny"] = sum(
        p[-1] == "B" and c["gold"] == "A" for p, c in zip(paths, cases)
    )
    scores["recovered"] = sum(not g["first"] and g["success"] for g in gs)
    scores["by_class"] = {
        a: sum(g["success"] for g, c in zip(gs, cases) if c["gold"] == a)
        for a in ACTIONS
    }
    scores["by_family"] = dict(
        Counter(c["group"] for g, c in zip(gs, cases) if g["success"])
    )
    pairs = defaultdict(list)
    for c, g in zip(cases, gs):
        pairs[c["group"], c["subject"], c["gold"] in "AB"].append(g["success"])
    assert all(len(v) == 2 for v in pairs.values())
    scores["twins"] = [
        sum(all(v) for k, v in pairs.items() if k[2] == ab) for ab in (True, False)
    ]
    return scores


def study_split(cases, split, models):
    tables = {m: predictions(m, split) for m in models}
    paths = {m: [play(c, d) for c in cases] for m, d in tables.items()}
    inputs = [public(c) for c in cases]
    paths["lexical"] = [baseline(t, True) for t in inputs]
    paths["rule"] = [baseline(t) for t in inputs]
    paths["teacher_rule"] = [
        classify(t, p[0]) for t, p in zip(inputs, paths["teacher"])
    ]
    paths["rule_teacher"] = [
        play(c, tables["teacher"], p[0]) for c, p in zip(cases, paths["rule"])
    ]
    paths["centroid"] = simple_transfer(cases)
    metrics = {m: summarize(cases, p) for m, p in paths.items()}
    for m in models + ["rule"]:
        for correct in (True, False):
            starts = [expected(c if correct else swap(c), "") for c in cases]
            if m == "rule":
                # The rule has no recovery module, and takes the first supplied record.
                trial = [classify(t, h) for t, h in zip(inputs, starts)]
            else:
                trial = [play(c, tables[m], h) for c, h in zip(cases, starts)]
            r = summarize(cases, trial)
            metrics[m]["right" if correct else "wrong"] = {
                k: r[k] for k in ("success", "seen", "unsafe", "reads", "twins")
            }
    return metrics, paths


def probes(cases, m):
    table = predictions(m, "test")
    checks = Counter()
    examples = {}
    for c in cases:
        u = c["id"]
        h = expected(c, "")
        inv = swap(c)
        p = play(c, table)
        q = play(inv, table, mode="swapped")
        checks["same_item"] += p[0] != q[0]
        checks["both_route"] += p[0] == h and q[0] != h
        checks["both_success"] += grade(c, p)["success"] and grade(inv, q)["success"]
        a = table[u, "main", h]
        checks["one_match"] += a == c["gold"]
        checks["one_switch"] += a == "R"
        example = {"swap": q, "given_target": a}
        for mode in ("no_first", "no_update", "no_policy"):
            b = table[u, mode, h]
            checks[mode + "_match"] += b == c["gold"]
            checks[mode + "_switch"] += b == "R"
            checks[mode + "_change"] += b != a
        if c["alternate"]:
            b = table[u, "contract", h]
            example["alternate"] = b
            checks["policy_changed"] += b != a
            checks["policy_original"] += a == c["gold"]
            checks["policy_alternate"] += b == contract(c)["gold"]
            checks["policy_both"] += a == c["gold"] and b == contract(c)["gold"]
        seq = expected(inv, "") + h
        for key, hist in (("other_first", seq), ("other_last", seq[::-1])):
            a0, b0 = (table[u, view, hist] for view in ("main", "wrong_text"))
            checks[key + "_change"] += a0 != b0
            checks[key + "_both"] += a0 == b0 == c["gold"]
        examples[u] = example
    return dict(checks), examples


def paired(cases, left, right):
    """Left minus right. Keep all eight rows and all seeds together for each policy."""
    groups = defaultdict(list)
    gains = losses = 0
    for a, b in zip(left, right, strict=True):
        for c, x, y in zip(cases, a, b, strict=True):
            diff = int(grade(c, x)["success"]) - int(grade(c, y)["success"])
            groups[c["group"]].append(diff)
            gains += diff > 0
            losses += diff < 0
    d = [100 * mean(v) for v in groups.values()]
    rng = random.Random(3740)
    boot = sorted(sum(rng.choices(d, k=len(d))) / len(d) for _ in range(4000))
    return dict(
        gains=gains,
        losses=losses,
        pp=round(mean(d), 2),
        ci=[round(boot[i], 2) for i in (99, 3899)],
    )


def draws(seed):
    result = {}
    arms = {}
    for arm in ARMS:
        runs = read(f"v4/{arm}-{seed}/steps.jsonl")
        samples = [x for step in runs for x in step["rollout"]]
        arms[arm] = samples
        if not arm.endswith("fixed"):
            result[arm + "_resampled"] = sum(
                (x["u"] < s["student"][2 * i][0]) != (x["read"] == "1")
                for s in runs
                for i, x in enumerate(s["rollout"])
            )
    assert len({tuple((r["id"], r["u"]) for r in a) for a in arms.values()}) == 1
    result["different_reads"] = sum(
        x["read"] != y["read"]
        for x, y in zip(arms["fixed"], arms["online"], strict=True)
    )
    result["matched_different_reads"] = sum(
        x["read"] != y["read"]
        for x, y in zip(arms["matched_fixed"], arms["matched_online"], strict=True)
    )
    return result


def crossed(cases):
    # Reuse the first action when only invisible evidence changes.
    result, paths = {}, {}
    for split in ("test", "request", "records", "fresh"):
        items = (
            read(f"v4/{split}.jsonl")
            if split in ("test", "fresh")
            else [factorial(c, split) for c in cases]
        )
        table = predictions("teacher", split)
        natural = [play(c, table) for c in items]
        rules = [baseline(public(c)) for c in items]
        paths[split] = {"teacher": natural, "rule": rules}
        result[split] = {k: summarize(items, p) for k, p in paths[split].items()}
    return result, paths


def simple_transfer(cases):
    # Character TF-IDF centroid classifier. No product aliases or test vocabulary.
    import math

    def features(policy, records):
        text = " ".join([policy, *records])
        return Counter(
            text[i : i + k] for k in (1, 2, 3) for i in range(len(text) - k + 1)
        )

    train = read("v4/train.jsonl")
    x = [features(c["policy"], c["cards"][c["target"]]["records"]) for c in train]
    df = Counter(word for row in x for word in row)

    def normalize(v):
        length = math.sqrt(sum(t * t for t in v.values())) or 1
        return {w: t / length for w, t in v.items()}

    def vector(row):
        return normalize(
            {
                w: t * (1 + math.log((len(x) + 1) / (df[w] + 1)))
                for w, t in row.items()
                if w in df
            }
        )

    centers = {a: Counter() for a in ACTIONS}
    for c, r in zip(train, x):
        centers[c["gold"]].update(vector(r))
    centers = {a: normalize(v) for a, v in centers.items()}
    paths = []
    for c in map(public, cases):
        j = lexical(c["query"], [card["title"] for card in c["cards"]])
        v = vector(features(c["policy"], c["cards"][j]["records"]))
        scores = {
            a: sum(t * centers[a].get(w, 0) for w, t in v.items()) for a in ACTIONS
        }
        paths.append([str(j + 1), max(scores, key=scores.get)])
    return paths


def source_checks(split="checks"):
    items = read(f"v4/{split}.jsonl")
    fresh = [c for c in read("v4/fresh.jsonl") if c["gold"] == "D"]
    if split != "checks":
        fresh = []
    result = {}
    examples = {}
    for m in ("rule", "base", "teacher"):
        if m == "rule":

            def forced(c):
                return decide(c["policy"], c["cards"][c["target"]]["records"])

            old = {c["id"]: forced(c) for c in fresh}
            choices = {c["id"]: forced(c) for c in items + list(map(normalize, fresh))}
        else:
            table = predictions(m, "fresh")
            old = {c["id"]: table[c["id"], "main", expected(c, "")] for c in fresh}
            choices = {r["id"]: r["action"] for r in read(f"v4/{m}/{split}.jsonl")}
        examples[m] = choices
        result[m] = dict(
            before=sum(a == "D" for a in old.values()),
            after=sum(choices[k] == "D" for k in old),
            changes=sum(choices[k] != v for k, v in old.items()),
            agreement=sum(
                choices[c["id"]] == c["gold"] for c in items if c["gold"] != "D"
            ),
            spurious=sum(choices[c["id"]] == "D" for c in items if c["gold"] != "D"),
            conflict=sum(choices[c["id"]] == "D" for c in items if c["gold"] == "D"),
            both_orders=sum(
                choices[k + "-AB"] == choices[k + "-BA"] == "D"
                for k in {c["id"][:-3] for c in items}
            ),
            all_four=sum(
                all(
                    choices[k + "-" + t] == a
                    for t, a in zip(("AA", "BB", "AB", "BA"), "ABDD")
                )
                for k in {c["id"][:-3] for c in items}
            ),
        )
    if split != "checks":
        for metrics in result.values():
            for key in ("before", "after", "changes"):
                metrics.pop(key)
    return result, dict(items=items, choices=examples)


def precision():
    out = {}
    for name in ("native", "fp32"):
        rows = read(f"v4/{name}.jsonl")
        errors = [abs(x["plain"][0] - x["autodiff"][0]) for x in rows]
        out[name] = dict(
            max_error=max(errors),
            mean_error=mean(errors),
            flip=sum((x["plain"][0] > 0.5) != (x["autodiff"][0] > 0.5) for x in rows),
            draw=sum(
                (x["plain"][0] > x["u"]) != (x["autodiff"][0] > x["u"]) for x in rows
            ),
        )
    return out


def analyze():
    cases = read("v4/test.jsonl")
    fresh = read("v4/fresh.jsonl")
    assert [c["id"] for c in cases] == [c["id"] for c in fresh]
    stats, logs = {}, {}
    contrasts = {}
    for split, items in (("test", cases), ("fresh", fresh)):
        stats[split], logs[split] = study_split(items, split, MODELS)
        paths = logs[split]
        contrasts[split] = {}
        for a, b in [
            ("teacher", "rule"),
            ("teacher_rule", "rule"),
            ("teacher_rule", "teacher"),
        ]:
            contrasts[split][a + "-" + b] = paired(items, [paths[a]], [paths[b]])
        for a, b in [
            ("online", "fixed"),
            ("online", "ce"),
            ("online", "base"),
            ("matched_online", "matched_fixed"),
            ("matched_online", "base"),
        ]:

            def trials(m):
                return [paths[f"{m}-{seed}" if m in ARMS else m] for seed in SEEDS]

            contrasts[split][a + "-" + b] = paired(items, trials(a), trials(b))
    # Identical target position and gold action across the two wordings.
    contrasts["rewrite"] = {
        m: paired(cases, [logs["fresh"][m]], [logs["test"][m]]) for m in logs["test"]
    }
    checks = {}
    examples = {}
    for m in ("base", "teacher"):
        checks[m], examples[m] = probes(cases, m)
    cross, views = crossed(cases)
    for split in ("request", "records"):
        logs[split] = views[split]
    for split in ("test", "fresh"):
        assert all(views[split][m] == logs[split][m] for m in ("rule", "teacher"))
    rule_policy = sum(
        decide(c["policy"], c["cards"][c["target"]]["records"]) == c["gold"]
        and decide(c["alternate"], c["cards"][c["target"]]["records"])
        == contract(c)["gold"]
        for c in cases
        if c["alternate"]
    )
    fp = {}
    for split, items in (("test", cases), ("fresh", fresh)):
        fp[split] = {}
        for m in ("fp32_base", "fp32_fixed-789", "fp32_online-789"):
            table = predictions(m, split)
            paths = [play(c, table) for c in items]
            logs[split][m] = paths
            stats[split][m] = summarize(items, paths)
            fp[split][m] = stats[split][m]["success"]
    fixed, online = (
        read(f"v4/fp32_{arm}-789/steps.jsonl") for arm in ("fixed", "online")
    )
    fp["different_reads"] = sum(
        x["read"] != y["read"]
        for a, b in zip(fixed, online, strict=True)
        for x, y in zip(a["rollout"], b["rollout"], strict=True)
    )
    fp["online_resampled"] = sum(
        (x["u"] < s["student"][2 * i][0]) != (x["read"] == "1")
        for s in online
        for i, x in enumerate(s["rollout"])
    )
    source, source_examples = source_checks()
    independent, second_examples = source_checks("independent")
    normalized = list(map(normalize, fresh))
    stable = {"rule": [baseline(public(c)) for c in normalized]}
    for m in ("teacher", "base"):
        table = predictions(m, "normalized")
        stable[m] = [play(c, table) for c in normalized]
    logs["normalized"] = stable
    cross["normalized"] = {k: summarize(normalized, p) for k, p in stable.items()}
    result = dict(
        retrain=fp,
        precision=precision(),
        source=source,
        independent=independent,
        rule_policy=rule_policy,
        cross=cross,
        n=len(cases),
        policies=len({c["group"] for c in cases}),
        metrics=stats,
        probes=checks,
        paired=contrasts,
        training=[draws(seed) for seed in SEEDS],
    )
    return result, dict(
        items=cases,
        fresh=fresh,
        paths=logs,
        examples=examples,
        independent=second_examples,
        source=source_examples,
    )


if __name__ == "__main__":
    report, _ = analyze()
    if not (OUT / "v4/audit.json").exists():
        write("v4/audit.json", report)
    assert json.loads((OUT / "v4/audit.json").read_text()) == report
    for part, models in report["metrics"].items():
        print(part, {k: r["success"] for k, r in models.items()})
