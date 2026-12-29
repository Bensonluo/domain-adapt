"""Matched initial lookup, first action and last action interventions."""

from collections import Counter

from adaptstack.agent.policy import choose, load, logits, play, token_ids
from adaptstack.agent.task import expert, grade, visible
from study import SEEDS, cases, read, write


def replay():
    items = cases("dev")
    net = load("sft")
    results = []
    raw = read("week36/sft.jsonl")
    for seed in SEEDS:
        for start in range(0, len(items), 8):
            group = items[start : start + 8]
            for kind in ("control", "lookup", "action", "placebo"):
                queries = [c.clean() if kind == "lookup" else c for c in group]
                histories = None
                if kind in ("action", "placebo"):
                    histories = [
                        [("ABC" if kind == "action" else "BCA")[c.target - 1]] for c in group
                    ]
                for row in play(net, queries, seed, starts=histories):
                    row.update(intervention=kind)
                    results.append(row)
    del net
    for r in raw:
        c = items[int(r["uid"][-3:])]
        seq = r["actions"]
        pos = len(seq) - 1
        if len(seq[-1]) == 1 and seq[-1] in "ABC":
            pos = min(6, len(seq))
        seq = seq[:pos] + [expert(c)[-1]]
        results.append(
            dict(
                uid=c.uid,
                seed=r["seed"],
                intervention="terminal",
                actions=seq,
                reason=grade(c, seq),
            )
        )
    control = {
        (r["uid"], r["seed"]): r["actions"] for r in results if r["intervention"] == "control"
    }
    assert all(r["actions"] == control[r["uid"], r["seed"]] for r in raw)
    write("week37/replay.jsonl", results)
    print(Counter(r["intervention"] for r in results if r["reason"] == "ok"), flush=True)


def judge():
    model, tok = load("teacher")
    items = cases("dev")
    rows = read("week36/sft.jsonl")
    # Match one attempt per task and add all other successes to inspect false negatives.
    selected = [r for r in rows if r["seed"] == 123 or r["reason"] == "ok"]
    outputs = []
    for order in ["YN", "NY"]:
        inputs = []
        for r in selected:
            c = items[int(r["uid"][-3:])]
            evidence = "；".join(c.fetch(i) for i in sorted(visible(c, r["actions"]))) or "无正文"
            prompt = (
                f"核对{c.site} v{c.version}归档区。模型实际看过：{evidence}。"
                f"轨迹：{','.join(r['actions'])}。ABC依次读1到3号。E后是来源编号和区码，"
                "必须与看过的指定版本完全一致。D仅当指定正文明确标注缺失时正确。"
                f"该记录合格吗？{order[0]}合格，{order[1]}不合格。"
            )
            inputs.append(
                list(
                    tok.apply_chat_template(
                        [dict(role="user", content=prompt)],
                        tokenize=True,
                        add_generation_prompt=True,
                    )
                )
            )
        for i in range(0, len(inputs), 8):
            vals = logits(model, inputs[i : i + 8], token_ids(tok, order)).tolist()
            for r, v in zip(selected[i : i + 8], vals, strict=True):
                p = choose(v, 0.0, 1.0)[1][0]
                outputs.append(
                    dict(
                        uid=r["uid"],
                        seed=r["seed"],
                        order=order,
                        positive=p >= 0.5,
                        prob=p,
                        rule=r["reason"] == "ok",
                        field_only=r["field"],
                    )
                )
    write("week37/judge.jsonl", outputs)
    print(Counter((r["order"], r["rule"], r["positive"]) for r in outputs))


if __name__ == "__main__":
    replay()
    judge()
