"""One retrieval change: retry by exact public metadata if initial evidence misses."""

from adaptstack.agent.policy import load, play
from adaptstack.agent.task import visible
from study import CACHE, cases, read, write


def fallback(case):
    matches = [
        d
        for i, d in enumerate(case.docs, 1)
        if i in visible(case, []) and d.site == case.site and d.version == case.version
    ]
    return case if matches else case.clean()


def run():
    net = load(str(CACHE / "demo-123.safetensors"))
    for part in ("dev", "new"):
        pairs = []
        for c in cases(part):
            before = play(net, [c], 123)[0]
            retry = fallback(c)
            after = play(net, [retry], 123)[0]
            pairs.append(dict(uid=c.uid, trigger=retry != c, before=before, after=after))
        if part == "dev":
            previous = {r["uid"]: r for r in read("week41/dev-small.jsonl") if r["mode"] == "small"}
            assert all(x["before"]["actions"] == previous[x["uid"]]["actions"] for x in pairs)
        write(f"week42/{part}.jsonl", pairs)
        print(
            part,
            sum(p["before"]["reason"] == "ok" for p in pairs),
            sum(p["after"]["reason"] == "ok" for p in pairs),
            flush=True,
        )


if __name__ == "__main__":
    run()
