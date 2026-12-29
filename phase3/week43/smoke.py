"""Run against the installed wheel, independent of the training environment."""

import json
import sys
import time
from importlib.metadata import version
from pathlib import Path

import adaptstack
from adaptstack.agent.task import cases, expert, grade


def smoke():
    start = time.perf_counter()
    assert sys.prefix != sys.base_prefix
    assert Path(adaptstack.__file__).is_relative_to(sys.prefix)
    assert version("adaptstack") == adaptstack.__version__ == "0.2.0rc1"
    root = Path(__file__).resolve().parents[1] / "results"
    cases_by_id = {c.uid: c for c in cases("dev")}
    records = [json.loads(line) for line in (root / "week36/sft.jsonl").read_text().splitlines()]
    assert len(records) == 180 and len({(r["uid"], r["seed"]) for r in records}) == 180
    exact = sum(grade(cases_by_id[r["uid"]], r["actions"]) == r["reason"] for r in records)
    assert exact == len(records)
    tests = [(c, expert(c)) for c in cases("new")]
    assert all(grade(c, a) == "ok" for c, a in tests)
    print(
        json.dumps(
            dict(
                python=sys.version.split()[0],
                package=version("adaptstack"),
                yaml=version("pyyaml"),
                raw=exact,
                success=sum(r["reason"] == "ok" for r in records),
                generated=len(tests),
                seconds=time.perf_counter() - start,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    smoke()
