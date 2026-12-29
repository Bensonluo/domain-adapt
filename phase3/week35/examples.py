from adaptstack.agent.task import expert, grade, verify_record
from study import cases, write


def examples():
    tasks = cases("dev")
    c = tasks[28]
    missing = next(x for x in tasks if not x.initial() and x.docs[x.target - 1].code == "缺失")
    examples = [
        ("retried", c, expert(c)),
        ("alternative", c, ["A", *expert(c)]),
        ("wrong citation", c, ["C", "E1X"]),
        ("unseen", c, ["E3X"]),
        ("old version", c, ["A", "E1Y"]),
        ("invalid argument", c, ["E4X"]),
        ("premature refusal", missing, ["D"]),
        ("verified absence", missing, expert(missing)),
        ("over budget", c, ["A"] * 7),
    ]
    return [
        dict(
            label=label,
            uid=case.uid,
            request=case.request(),
            actions=actions,
            reason=grade(case, actions),
            **verify_record(case, actions),
        )
        for label, case, actions in examples
    ]


if __name__ == "__main__":
    write("week35/examples.jsonl", examples())
