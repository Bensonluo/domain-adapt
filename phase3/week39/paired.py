"""Pair teacher preferences with student outcomes on the same diagnostic tasks."""

from collections import Counter

from adaptstack.agent.task import LIMIT
from study import OUT, SEEDS, cases, read, write


def preferences(model, extra):
    rows = [r for r in read(f"week39/{model}-fixed.jsonl") if r["extra"] == extra]
    return {r["uid"]: "ABCDE"[r["p"].index(max(r["p"]))] for r in rows}


def effects():
    pool = [c for c in cases("dev") if c.target not in c.initial()]
    warm = preferences("small", False)
    ref = {r["uid"]: r for r in read("week38/demo-123/dev.jsonl") if r["seed"] == 123}
    records = []
    for teacher, arm in [
        ("strong", "full"),
        ("strong", "externalplus"),
        ("small", "selfplus"),
        ("base", "base"),
        ("base", "baseplus"),
    ]:
        pred = preferences(teacher, arm.endswith("plus"))
        week = 38 if arm == "full" else 39
        students = [{r["uid"]: r for r in read(f"week{week}/{arm}-{s}/dev.jsonl")} for s in SEEDS]
        for c in pool:
            k = c.uid
            target = "ABC"[c.target - 1]
            before = warm[k]
            choice = pred[k]
            if before == choice:
                continue
            group = (
                "teacher_only"
                if choice == target
                else ("warm_only" if before == target else "neither")
            )
            records.append(
                dict(
                    arm=arm,
                    uid=k,
                    group=group,
                    target=target,
                    teacher=choice,
                    warm=before,
                    origin=ref[k]["actions"],
                    origin_ok=ref[k]["reason"] == "ok",
                    draws=[
                        dict(train_seed=s, first=r[k]["actions"][0][0], ok=r[k]["reason"] == "ok")
                        for s, r in zip(SEEDS, students, strict=True)
                    ],
                )
            )
    return records


def audit():
    out = {}
    for path in sorted(OUT.glob("week3[89]/*/steps.jsonl")):
        steps = read(path.relative_to(OUT))
        skipped = [r["step"] for r in steps if r.get("skipped", False)]
        requested = [sum(a in ("A", "B", "C") for a in seq) for r in steps for seq in r["actions"]]
        out[path.parent.name] = dict(
            iterations=len(steps),
            skipped=skipped,
            updates=len(steps) - len(skipped),
            requested=sum(requested),
            executed=sum(min(n, LIMIT) for n in requested),
        )
    return out


if __name__ == "__main__":
    rows = effects()
    write("week39/disagreements.jsonl", rows)
    write("week39/updates.json", audit())
    print(Counter((r["arm"], r["group"]) for r in rows))
