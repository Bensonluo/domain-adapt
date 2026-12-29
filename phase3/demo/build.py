"""Render a standalone replay. Only synthetic records and observed actions are embedded."""

import json
from pathlib import Path

from study import cases, read
from week35.registry import tasks as registry


def build():
    root = Path(__file__).parent
    models = {
        "Phase 2 · SFT": "week36/sft",
        "3B 教师": "week36/teacher",
        "多轮示范": "week38/demo-123/dev",
        "完整 OPD": "week38/full-123/dev",
        "每轮决策 OPD": "week38/gate-123/dev",
        "延后停止": "week38/defer-123/dev",
        "教师补充证据": "week39/externalplus-123/dev",
    }
    runs = {
        k: {r["uid"]: r for r in read(v + ".jsonl") if r["seed"] == 123} for k, v in models.items()
    }
    for k, tag in [
        ("替换初检", "lookup"),
        ("替换首次动作", "action"),
        ("对照读错", "placebo"),
        ("重填终态", "terminal"),
    ]:
        runs[k] = {
            r["uid"]: r
            for r in read("week37/replay.jsonl")
            if r["seed"] == 123 and r["intervention"] == tag
        }
    runs["目录补检"] = {r["uid"]: r["after"] for r in read("week42/dev.jsonl")}
    runs["首次读取校正"] = {r["uid"]: r["after"] for r in read("week42/guard-dev.jsonl")}
    tasks = []
    for c in cases("dev"):
        options = {}
        for key, group in runs.items():
            r = group[c.uid]
            clean = key == "替换初检" or (key == "目录补检" and c.target not in c.initial())
            options[key] = dict(
                seq=r["actions"],
                why=r["reason"],
                seen=c.clean().initial() if clean else c.initial(),
            )
        tasks.append(
            dict(
                id=c.uid,
                kind=c.kind,
                site=c.site,
                v=c.version,
                slot=c.target,
                docs=[c.fetch(i) for i in (1, 2, 3)],
                choices=options,
            )
        )
    cost = json.loads((root.parent / "results/week41/test.json").read_text())
    rule = read("week42/rule.jsonl")
    baseline = dict(
        n=len(rule),
        ok=sum(r["reason"] == "ok" for r in rule),
        reads=sum(r["calls"] - 1 for r in rule),
    )
    # One training seed and one draw. All main slots are available for within-request replay.
    paths = {}
    for title, model in [
        ("示范起点", "warm"),
        ("每轮决策", "decision-123"),
        ("固定轨迹", "fixed-123"),
        ("在线反向 KL", "online-123"),
        ("在线前向 KL", "forward-123"),
        ("纠错示范", "repair-123"),
        ("原始 3B", "raw-123"),
        ("3B 加正文", "preview-123"),
        ("自然开始", "natural-123"),
    ]:
        paths[title] = {
            (r["uid"], r["mode"]): r for r in read(f"v2/{model}/test.jsonl") if r["seed"] == 123
        }
    paths["外部补查一次"] = {
        (r["uid"], r["mode"]): r for r in read("v2/recover.jsonl") if r["seed"] == 123
    }
    paired = []
    for c in registry("test"):
        choices = {}
        for mode in ("natural", "right", "wrong1", "wrong2", "wrong3"):
            choices[mode] = {}
            for title, log in paths.items():
                r = log[c.uid, mode]
                a = r["actions"]
                assert c.grade(a) == r["reason"]
                choices[mode][title] = dict(
                    seq=a, why=r["reason"], tools=c.observe(a), forced=r.get("forced_recovery")
                )
        paired.append(
            dict(
                id=c.uid,
                question=c.question,
                directory=c.request().splitlines()[1],
                choices=choices,
            )
        )
    data = json.dumps(
        dict(tasks=tasks, cost=cost, baseline=baseline, paired=paired), ensure_ascii=False
    ).replace("<", "\\u003c")
    (root / "index.html").write_text((root / "template.html").read_text().replace("/*DATA*/", data))


if __name__ == "__main__":
    build()
