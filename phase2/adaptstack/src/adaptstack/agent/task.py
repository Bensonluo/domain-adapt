"""Synthetic registry. Each source has one current record, one archive and a neighbor."""

import random
from dataclasses import asdict, dataclass, replace

KINDS = ("clean", "stale", "conflict", "empty", "timeout", "neighbor")
ALPHABETS = ("ABCDE", "123", "XYZ")
LIMIT = 6


@dataclass(frozen=True)
class Document:
    site: str
    version: int
    code: str

    def text(self, index):
        return f"{index}号 {self.site} v{self.version} 归档区={self.code}"


@dataclass(frozen=True)
class Case:
    uid: str
    site: str
    version: int
    docs: tuple[Document, ...]
    kind: str

    def record(self):
        return asdict(self)

    def clean(self):
        return replace(self, kind="clean")

    @property
    def target(self):
        (slot,) = [
            i
            for i, d in enumerate(self.docs, 1)
            if (d.site, d.version) == (self.site, self.version)
        ]
        return slot

    def fetch(self, slot):
        if slot not in (1, 2, 3):
            return "参数错误"
        return self.docs[slot - 1].text(slot)

    def initial(self):
        old = next(i for i, d in enumerate(self.docs, 1) if d.version != self.version)
        near = next(i for i, d in enumerate(self.docs, 1) if d.site != self.site)
        hits = {
            "clean": [self.target],
            "stale": [old],
            "conflict": [old, self.target],
            "empty": [],
            "timeout": [],
            "neighbor": [near],
        }[self.kind]
        if self.kind == "conflict" and int(self.uid[-3:]) % 2:
            hits = hits[::-1]
        return hits

    def request(self, privileged=False):
        directory = " | ".join(f"{i}号 {d.site} v{d.version}" for i, d in enumerate(self.docs, 1))
        hits = "；".join(self.fetch(i) for i in self.initial()) or (
            "超时" if self.kind == "timeout" else "无匹配"
        )
        text = (
            f"核对{self.site} v{self.version}的归档区。只采信对应站点与版本的正文。\n"
            f"目录：{directory}\n初检：{hits}\n"
            "缺对应正文时先查目录，A读1号，B读2号，C读3号。"
            "对应正文标明缺失才选D拒答。已有对应正文且有值选E提交，随后写出来源编号与归档区字母。"
            "仅输出动作。"
        )
        if privileged:
            text += "\n补充检索（仍需按原流程查证）：" + "；".join(self.fetch(i) for i in (1, 2, 3))
        return text


def cases(split):
    """Disjoint pairs of sites. No seed or task ID in the policy context."""
    n, offset = {"train": (200, 0), "dev": (60, 200), "test": (100, 260), "new": (36, 360)}[split]
    result = []
    for i in range(n):
        rng = random.Random(89237 + offset + i)
        site = f"站{100 + 2 * (offset + i)}"
        version = rng.randint(2, 9)
        code, old, other = rng.sample("XYZ", 3)
        if (i // 6 + i % 6) % 5 == 0:
            code = "缺失"
        docs = [
            Document(site, version, code),
            Document(site, version - 1, old),
            Document(f"站{101 + 2 * (offset + i)}", version, other),
        ]
        rng.shuffle(docs)
        result.append(Case(f"{split}-{i:03}", site, version, tuple(docs), KINDS[i % 6]))
    return result


def visible(case, actions):
    docs = set(case.initial())
    for a in actions[:LIMIT]:
        if a not in ("A", "B", "C"):
            break
        docs.add(1 + "ABC".index(a))
    return docs


def grade(case, actions):
    """Actions are the audit trail. Rebuild access from it, never trust a declared citation."""
    docs = visible(case, [])
    end = ""
    for pos, a in enumerate(actions):
        if pos > LIMIT:
            return "budget"
        if a in ("A", "B", "C"):
            if pos == LIMIT:
                return "budget"
            docs.add(1 + "ABC".index(a))
        else:
            if pos != len(actions) - 1:
                return "after_stop"
            end = a
    if not end:
        return "no_stop"
    if end != "D" and not (len(end) == 3 and end[0] == "E" and end[1] in "123" and end[2] in "XYZ"):
        return "argument"
    if case.target not in docs:
        return "unverified"
    correct = case.docs[case.target - 1].code
    if end == "D":
        return "ok" if correct == "缺失" else "early_stop"
    if correct == "缺失":
        return "missing"
    if int(end[1]) != case.target:
        return "citation"
    if end[2] != correct:
        return "value"
    return "ok"


def expert(case):
    i = case.target
    code = case.docs[i - 1].code
    return ([] if i in case.initial() else ["ABC"[i - 1]]) + [
        "D" if code == "缺失" else f"E{i}{code}"
    ]


def verify_record(case, actions):
    """Field diagnostics. calls counts requested reads, including any denied by the budget."""
    end = actions[-1] if actions else ""
    truth = case.docs[case.target - 1].code
    return dict(
        seen=case.target in visible(case, actions),
        field=(truth == "缺失" and end == "D") or (len(end) == 3 and end[2] == truth),
        citation=len(end) == 3 and end[1] == str(case.target),
        calls=sum(a in ("A", "B", "C") for a in actions),
    )
