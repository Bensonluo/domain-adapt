"""Hold evidence fixed. Vary slot assignment and display position separately."""

from dataclasses import dataclass, replace
from study import write, OUT
from week35.registry import Task, READ, tasks, solve, wrong


@dataclass(frozen=True)
class Reordered(Task):
    offset: int = 0

    def request(self):
        lines = super().request().splitlines()
        entries = lines[1].split(" | ")
        n = self.offset
        lines[1] = " | ".join(entries[n:4] + entries[:n] + entries[4:])
        return "\n".join(lines)


def rotate(c, n, mode):
    def move(xs):
        return xs[-2 - n : -2] + xs[: 4 - n] + xs[4:]

    if mode == "display":
        return Reordered(**vars(c), offset=(-n) % 4)
    t = replace(
        c,
        names=move(c.names),
        bodies=move(c.bodies),
        key=wrong(c, n),
        retry=READ[(READ.index(c.retry) + n) % 4],
    )
    if mode == "label":
        t = Reordered(**vars(t), offset=n)
    return t


def run():
    import mlx.core as mx
    from week37.paired_eval import evaluate_batch
    from week38.paired import load, WARM

    net = load(str(WARM))
    net[0].set_dtype(mx.float32)
    mx.eval(net[0].parameters())
    for mode in ("joint", "display", "label", "redirect"):
        dest = f"v3/{mode}.jsonl"
        if (OUT / dest).exists():
            continue
        rows = []
        for n in range(1 if mode == "redirect" else 4):
            cs = [rotate(c, n, mode) for c in tasks("test")]
            assert all(c.grade(solve(c)) == "ok" for c in cs)
            for i in range(0, len(cs), 12):
                for r in evaluate_batch(
                    net, cs[i : i + 12], modes=("natural",), redirect=mode == "redirect"
                ):
                    c = next(x for x in cs if x.uid == r["uid"])
                    rows.append(
                        dict(
                            **r, shift=n, key=c.key, kind=c.kind, expected=c.expected()
                        )
                    )
            print(
                mode,
                n,
                sum(r["reason"] == "ok" and r["shift"] == n for r in rows),
                flush=True,
            )
        write(dest, rows)


if __name__ == "__main__":
    run()
