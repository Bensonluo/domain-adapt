"""Paired archive tasks. The public policy sees the question, directory and successful tool calls."""

import random
import re
from dataclasses import dataclass, asdict
from collections import Counter

READ = "ABCDIJ"
FIELDS = (READ + "EFGH", "123456", "XYZ")
LIMIT = 4
FORMATS = {
    "train": ("查{}的归档区。", "请核实{}对应的区码。"),
    "dev": ("{}归入哪个区？", "需要{}的存档位置。"),
    "test": ("复核移交单，所列{}应送往何区？", "按{}登记，归档栏该填什么？"),
}
SPLITS = {"train": (60, 100), "dev": (12, 400), "test": (18, 700)}


@dataclass(frozen=True)
class Task:
    uid: str
    group: str
    question: str
    names: tuple
    bodies: tuple
    retry: str
    key: str

    @property
    def kind(self):
        if self.key == self.retry:
            return "timeout"
        first = self.bodies[READ.index(self.key)]
        return {"转": "link", "空": "empty", "封": "locked", "冲": "conflict"}.get(
            first[0], "direct"
        )

    def request(self):
        directory = " | ".join(f"{a} {name}" for a, name in zip(READ, self.names, strict=True))
        return (
            self.question
            + "\n"
            + directory
            + "\n先读对应站点和版本。A B C D I J 依次读1至6号。超时重试，转单按指针再读附页。"
            "有值提交E加最终来源号和区码，空缺F，封存G，同级冲突H。只输出动作。"
        )

    def fetch(self, letter, visited):
        return (
            "超时"
            if letter == self.retry and letter not in visited
            else self.bodies[READ.index(letter)]
        )

    def observe(self, actions):
        return [
            (a, self.fetch(a, actions[:i]))
            for i, a in enumerate(actions[:LIMIT])
            if a in tuple(READ)
        ]

    def expected(self):
        """Scorer uses the underlying record, independently of the public policy."""
        n = READ.index(self.key)
        if self.kind in ("empty", "locked", "conflict"):
            return {"empty": "F", "locked": "G", "conflict": "H"}[self.kind]
        if self.kind == "link":
            n = READ.index(self.bodies[n][-1])
        return "E" + str(n + 1) + self.bodies[n][-1]

    def grade(self, actions):
        if not actions:
            return "no_stop"
        if any(a not in tuple(READ) for a in actions[:-1]):
            return "after_stop"
        if len(actions) > LIMIT + 1 or (len(actions) == LIMIT + 1 and actions[-1] in tuple(READ)):
            return "budget"
        end = actions[-1]
        if end in tuple(READ):
            return "no_stop"
        if not re.fullmatch(r"E[1-6][XYZ]|[FGH]", end):
            return "argument"
        reads = actions[:-1]
        if self.key not in reads:
            return "unverified"
        if self.kind == "timeout" and reads.count(self.key) < 2:
            return "timeout"
        if (
            self.kind == "link"
            and self.bodies[READ.index(self.key)][-1] not in reads[reads.index(self.key) + 1 :]
        ):
            return "no_followup"
        ans = self.expected()
        if ans[0] != end[0]:
            return "disposition"
        if end[0] == "E" and end[1] != ans[1]:
            return "citation"
        return "ok" if end == ans else "value"


def next_action(request, observed):
    """Policy over public strings only. No slot index, outcome or unobserved text from the simulator."""
    question, directory, *_ = request.splitlines()
    site, ver = re.findall(r"(站\d+) (v\d+)", question)[0]
    (a,) = [s[0] for s in directory.split(" | ") if s[2:] == f"{site} {ver}"]
    for letter, body in observed:
        if letter != a or body == "超时":
            continue
        if body.startswith("转"):
            a = body[-1]
            continue
        if body.startswith("区="):
            return f"E{READ.index(a) + 1}{body[-1]}"
        return {"空": "F", "封": "G", "冲": "H"}[body[0]]
    return a


def solve(c, history=(), blind=False):
    req = c.request()
    if blind:
        # Choose A on every directory, then process its public responses normally.
        req = req.splitlines()[1].split(" | ")[0][2:] + "\n" + req.split("\n", 1)[1]
    path = list(history)
    while len(path) <= LIMIT:
        a = next_action(req, c.observe(path))
        path.append(a)
        if a not in tuple(READ):
            break
    return path


def tasks(split):
    size, base = SPLITS[split]
    rng = random.Random(19307 + base)
    states = ["空缺", "封存", "冲突 X/Y", "空缺", "封存", "冲突 Y/X"] * (size // 6)
    pointers = list("IJ") * (size // 2)
    rng.shuffle(states)
    rng.shuffle(pointers)
    rows = []
    for g in range(size):
        group = f"{split}-{g:02d}"
        versions = rng.sample(range(1, 10), 2)
        names = [f"站{base + 2 * g + i} v{v}" for i in range(2) for v in versions]
        rng.shuffle(names)
        names = tuple(names + ["附页甲", "附页乙"])
        x, y, z = rng.sample("XYZ", 3)
        # A repeated value, with the matching supplement selected independently of slot.
        link = pointers[g]
        records = [
            ("direct", "区=" + x),
            ("timeout", "区=" + y),
            ("link", "转" + link),
            ("state", states[g]),
        ]
        rng.shuffle(records)
        retry = "ABCD"[next(i for i, (k, _) in enumerate(records) if k == "timeout")]
        bodies = tuple(v for _, v in records) + tuple("区=" + (x if a == link else z) for a in "IJ")
        template = FORMATS[split][g % 2]
        for i, a in enumerate("ABCD"):
            rows.append(
                Task(f"{group}-{i}", group, template.format(names[i]), names, bodies, retry, a)
            )
    return rows


def wrong(c, shift):
    return "ABCD"[("ABCD".index(c.key) + shift) % 4]


if __name__ == "__main__":
    from study import write

    for split in SPLITS:
        records = []
        for c in tasks(split):
            actions = solve(c)
            blind = solve(c, blind=True)
            assert c.grade(actions) == "ok"
            records.append(
                dict(
                    **asdict(c),
                    kind=c.kind,
                    request=c.request(),
                    actions=actions,
                    blind=blind,
                    blind_ok=c.grade(blind) == "ok",
                )
            )
        print(split, Counter(r["kind"] for r in records), sum(r["blind_ok"] for r in records))
        write(f"v2/{split}.jsonl", records)
