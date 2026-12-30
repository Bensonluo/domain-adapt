"""Build an offline, local-only replay of checked-in experiment records."""

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[1] / "results"


def read(name):
    return json.loads((RESULTS / name).read_text())


def rows(name):
    return [json.loads(s) for s in (RESULTS / name).read_text().splitlines()]


def collect():
    base = [r["sft"] for r in rows("week23_pipeline/predictions.jsonl")]
    data = {"SFT": base, "OPD 96": rows("week24_opd/predictions.jsonl")}
    stats = read("week28_stability/statistics.json")
    times = {"OPD 96": read("week24_opd/week24_summary.json")["train_seconds"]}
    for r in rows("week28_stability/predictions.jsonl"):
        data.setdefault(r["arm"], []).append(r)
    times.update({k: v["seconds"] for k, v in stats["arms"].items()})
    budget = read("week27_methods/statistics.json")["online_budget_s"]
    for group, filename in [("statistics", "predictions"), ("reselect", "reselect_predictions")]:
        report = read("week27_methods/" + group + ".json")
        if report["online_budget_s"] != budget:
            raise ValueError("Selection retest and initial training use different time budgets")
        for r in rows("week27_methods/" + filename + ".jsonl"):
            if r["arm"].startswith("rs_sft-"):
                continue
            suffix = " · 32" if r["budget"] == "equal_prompts" else " · time"
            name = r["arm"] + suffix
            times[name] = report["arms"][r["arm"]][r["budget"]]["seconds"]
            data.setdefault(name, []).append(r)
    ids = [r["id"] for r in base]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate item")
    vectors = {}
    for name, records in data.items():
        if [(r["id"], r["gold"]) for r in records] != [(r["id"], r["gold"]) for r in base]:
            raise ValueError(f"Unpaired records for {name}")
        vectors[name] = [[r["pred"], *r["probs"]] for r in records]
    traces = {
        k: [
            {
                key: h[key]
                for key in (
                    "update",
                    "train_id",
                    "eos",
                    "sample_s",
                    "teacher_s",
                    "update_s",
                    "by_token",
                )
            }
            for h in v["history"]
        ]
        for k, v in stats["arms"].items()
    }
    votes = {}
    transfer = {}
    for row in rows("week31_transfer/predictions.jsonl"):
        target = transfer.setdefault(row["dataset"], {})
        if row["arm"] == "teacher_disagreement":
            votes[row["id"]] = row["pred"]
            continue
        target.setdefault(row["arm"], []).append(row)
    slices = {}
    for name, arms in transfer.items():
        reference = arms["base"]
        pairs = [(r["id"], r["gold"]) for r in reference]
        if len({r["id"] for r in reference}) != len(pairs) or any(
            [(r["id"], r["gold"]) for r in items] != pairs for items in arms.values()
        ):
            raise ValueError(f"Unpaired records for {name}")
        slices[name] = dict(
            ids=[r["id"] for r in reference],
            gold=[r["gold"] for r in reference],
            pred={arm: [[r["pred"], *r["probs"]] for r in items] for arm, items in arms.items()},
            seconds={},
            teacher=[votes.get(r["id"]) for r in reference],
        )
    rotation = {}
    for r in rows("week27_methods/rotation_predictions.jsonl"):
        item = rotation.setdefault(str(r["id"]), {"gold": r["gold"], "arms": {}})
        order = item["arms"].setdefault(r["arm"], [None] * 5)
        assert r["gold"] == item["gold"] and order[r["shift"]] is None
        order[r["shift"]] = r["pred"]
    assert len(rotation) == 193 and all(
        len(r["arms"]) == 3 and all(all(a) for a in r["arms"].values()) for r in rotation.values()
    )
    return dict(
        rotation=rotation,
        slices=slices,
        ids=ids,
        gold=[r["gold"] for r in base],
        pred=vectors,
        seconds=times,
        traces=traces,
        profile=read("week29_efficiency/profile.json"),
        budget=budget,
        teacher=[r[0] for r in vectors["teacher-3B"]],
    )


def build():
    payload = json.dumps(collect(), ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    template = (HERE / "template.html").read_text()
    page = template.replace("/*RESULTS*/", payload.replace("<", r"\u003c"))
    (HERE / "index.html").write_text(page)
    return page.encode()


def serve(page, port):
    class Replay(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path not in ("/", "/index.html"):
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(page)))
            self.end_headers()
            self.wfile.write(page)

    with ThreadingHTTPServer(("127.0.0.1", port), Replay) as server:
        print(f"http://127.0.0.1:{port}/", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serve", action="store_true")
    parser.add_argument(
        "--port", type=int, default=8732, choices=range(1024, 65536), metavar="PORT"
    )
    args = parser.parse_args()
    page = build()
    if args.serve:
        serve(page, args.port)
