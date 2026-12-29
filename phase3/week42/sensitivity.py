"""Isolate order, request, and pointer dependence using the same weights and prompts."""

from dataclasses import replace
from study import CACHE, write, OUT, cases
from week35.registry import tasks, READ
from week38.paired import play, load


def test_order():
    from adaptstack.agent.policy import play as old_play
    from adaptstack.agent.task import Case

    class Reversed(Case):
        def initial(self):
            return super().initial()[::-1]

    rows = []
    for label in ("demo-123", "sft"):
        net = load(str(CACHE / "demo-123.safetensors") if label == "demo-123" else label)
        items = [c for c in cases("dev") + cases("test") if c.kind == "conflict"]
        for seed in (123, 456, 789):
            for i in range(0, len(items), 8):
                cs = items[i : i + 8]
                a = old_play(net, cs, seed)
                b = old_play(net, [Reversed(**vars(c)) for c in cs], seed)
                for x, y in zip(a, b, strict=True):
                    assert x["tokens"][0]["n"] == y["tokens"][0]["n"]
                    rows.append(dict(model=label, original=x, flipped=y))
    write("v2/order.jsonl", rows)


def flip(c):
    i = READ.index(c.key)
    bodies = list(c.bodies)
    bodies[i] = "转" + ("J" if bodies[i] == "转I" else "I")
    return replace(c, bodies=tuple(bodies))


def test_pointer():
    cs = [c for c in tasks("test") if c.kind == "link"]
    rows = []
    for name in ("warm", "online-123", "fixed-123"):
        net = load(str(CACHE / f"v2-{name}.safetensors"))
        for seed in (123, 456):
            for i in range(0, len(cs), 12):
                group = cs[i : i + 12]
                starts = [[c.key] for c in group]
                a = play(net, group, starts, seed)
                b = play(net, [flip(c) for c in group], starts, seed)
                for x, y in zip(a, b, strict=True):
                    rows.append(dict(model=name, original=x, flipped=y))
    write("v2/pointers.jsonl", rows)


if __name__ == "__main__":
    if not (OUT / "v2/order.jsonl").exists():
        test_order()
    test_pointer()
