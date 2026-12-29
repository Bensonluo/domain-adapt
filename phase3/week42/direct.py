"""An observable metadata guard on the first read. No answer, label or evaluation access."""

from study import CACHE, cases, read, write


def directory_guard(c, history, sampled):
    if history or sampled not in ("A", "B", "C"):
        return sampled
    matches = [i for i, d in enumerate(c.docs) if d.site == c.site and d.version == c.version]
    if len(matches) != 1 or matches[0] + 1 in c.initial():
        return sampled
    return "ABC"[matches[0]]


def run():
    from adaptstack.agent.policy import load, play

    net = load(str(CACHE / "demo-123.safetensors"))
    for split in ("dev", "new"):
        group = cases(split)
        old = read(f"week42/{split}.jsonl")
        results = []
        for c, r in zip(group, old, strict=True):
            baseline = r["before"]
            after = play(net, [c], 123, policy=directory_guard)[0]
            results.append(
                dict(
                    uid=c.uid,
                    original=baseline["actions"][0],
                    intervention=after["actions"][0] != baseline["actions"][0],
                    before=baseline["reason"],
                    after=after,
                )
            )
        write(f"week42/guard-{split}.jsonl", results)
        print(
            split,
            sum(r["intervention"] for r in results),
            sum(r["after"]["reason"] == "ok" for r in results),
            flush=True,
        )


def by_metadata(site, version, directory, initial, fetch):
    """Deterministic reference for this template. Takes no Case, labels or hidden codes."""
    slots = [i for i, pair in enumerate(directory, 1) if pair == (site, version)]
    if len(slots) != 1:
        return []
    slot = slots[0]
    actions = []
    text = initial.get(slot)
    if text is None:
        actions.append("ABC"[slot - 1])
        text = fetch(slot)
    prefix = f"{slot}号 {site} v{version} 归档区="
    if not text.startswith(prefix):
        return actions
    val = text.removeprefix(prefix)
    if val == "缺失":
        actions.append("D")
    elif val in ("X", "Y", "Z"):
        actions.append(f"E{slot}{val}")
    return actions


def rule_baseline():
    from adaptstack.agent.task import grade

    rows = []
    for case in cases("test"):
        actions = by_metadata(
            case.site,
            case.version,
            [(d.site, d.version) for d in case.docs],
            {i: case.fetch(i) for i in case.initial()},
            case.fetch,
        )
        rows.append(
            dict(uid=case.uid, actions=actions, reason=grade(case, actions), calls=len(actions))
        )
    return rows


if __name__ == "__main__":
    run()
    write("week42/rule.jsonl", rule_baseline())
