"""Replay W19/20 from saved answers, students and scores. No model or new judgement."""

from collections import Counter
import json
from pathlib import Path
from artifact_lineage import digest_files, read_manifest
from prepare_onpolicy_data import lead_letter
from summarize_week20 import teacher_top1

ROOT = Path(__file__).resolve().parents[1] / "results"
DATA = ROOT / "week20_distill/data"


def load(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def blind_key(item):
    # Gold and correctness never enter this key. Equal keys keep generation order.
    return item["score"], lead_letter(item["text"]), -len(item["text"])


def run():
    archive = read_manifest(Path(__file__).with_name("week20_lineage.json"))["data"]
    for stage, name in (
        ("samples", "student_samples.jsonl"),
        ("scores", "judge_scores.jsonl"),
        ("logits", "teacher_topk_logits.jsonl"),
    ):
        if digest_files([DATA / name]) != archive[stage]["output_sha256"]:
            raise ValueError(f"Archived {stage} output differs from the original manifest")
    scores = {
        (r["question_id"], r["sample_idx"]): r["score"]
        for r in load(DATA / "judge_scores.jsonl")
    }
    assert len(scores) == 16000
    old = {r["question_id"]: r for r in load(DATA / "rs_teacher_sft.jsonl")}
    answers = {
        r["question_id"]: r
        for r in load(ROOT / "week19_distill/data/teacher_answers.jsonl")
    }
    logits = teacher_top1(DATA.parent)
    assert len(logits) == len(answers) == len(old)
    strict, changes = [], []
    counts = Counter()
    for r in load(DATA / "student_samples.jsonl"):
        q = r["question_id"]
        gold = r["gold"]
        label, decoded = logits[q]
        assert old[q]["gold"] == answers[q]["gold"] == label == gold
        counts["generated_correct"] += answers[q]["teacher_letter"] == gold
        counts["exact_letter_correct"] += decoded == gold
        counts["first_character_correct"] += decoded[:1] == gold
        candidates = [
            dict(s, idx=i, score=scores[q, i]) for i, s in enumerate(r["samples"])
        ]
        assert len(candidates) == 8 and all(1 <= s["score"] <= 5 for s in candidates)
        best = max(candidates, key=blind_key)
        tied = [s for s in candidates if s["score"] == best["score"]]
        legacy = max(tied, key=lambda s: (s["correct"], *blind_key(s)[1:]))
        assert legacy["text"] == old[q]["completion"]
        counts["covered"] += any(s["correct"] for s in candidates)
        counts["ties"] += len(tied) > 1
        counts["mixed_ties"] += len({s["correct"] for s in tied}) > 1
        counts["legacy_correct"] += legacy["correct"]
        counts["blind_correct"] += best["correct"]
        if best["idx"] != legacy["idx"]:
            changes.append(dict(question_id=q, legacy=legacy["idx"], blind=best["idx"]))
        strict.append(dict(old[q], completion=best["text"]))
    assert len(strict) == len({r["question_id"] for r in strict}) == len(old) == 2000
    for arm in ("mcq", "both"):
        counts[arm + "_fallback"] = sum(
            r["source"] != "student" for r in load(DATA / f"rs_{arm}_sft.jsonl")
        )
    summary = dict(n=len(strict), changed=len(changes), **counts)
    print(summary)
    return summary, changes, strict


if __name__ == "__main__":
    summary, changes, strict = run()
    dest = DATA.parent / "selection_v2"
    dest.mkdir(exist_ok=True)
    corpus = dest / "strict_sft.jsonl"
    strict.sort(key=lambda r: r["question_id"])
    if corpus.exists():
        assert load(corpus) == strict
    else:
        with corpus.open("x") as out:
            for row in strict:
                print(json.dumps(row, ensure_ascii=False), file=out)
    report = dest / "replay.json"
    result = dict(summary=summary, changes=changes)
    if report.exists():
        assert json.loads(report.read_text()) == result
    else:
        with report.open("x") as out:
            json.dump(result, out, indent=2)
