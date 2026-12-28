"""Frozen, four-choice transfer evaluation. No test-set training."""

import csv
import json
from pathlib import Path

from adaptstack.config import load_config
from adaptstack.eval.pipeline import score
from adaptstack.core.io import write_json_atomic
from adaptstack.data.pipeline import key, prompt
from adaptstack.training.distill.local import CFG, MODELS, RESULTS, RUN, baseline
from adaptstack.training.distill.opd import digest
from adaptstack.training.distill.trajectories import train
from adaptstack.training.distill.trials import config, interval, teacher_for, write_rows
from adaptstack.training.pipeline import load_student, save, train_sft

CMMLU = Path("phase1/data/cmmlu_local")
OUT = RESULTS / "week31_transfer"


def cmmlu(subjects, split):
    rows = []
    for name in subjects:
        with (CMMLU / split / (name + ".csv")).open(encoding="utf-8-sig") as handle:
            for i, r in enumerate(csv.DictReader(handle)):
                rows.append(
                    dict(
                        id=f"{name}/{split}/{i}",
                        question=r["Question"],
                        option={k: r[k] for k in "ABCD"},
                        answer=r["Answer"],
                    )
                )
    return rows


def clean(rows, occupied):
    unique = []
    for row in rows:
        stem = key(row["question"])
        if not stem or stem in occupied:
            continue
        if sorted(row["option"]) != list("ABCD") or row["answer"] not in "ABCD":
            raise ValueError(row["id"])
        if len({x.strip() for x in row["option"].values() if x.strip()}) != 4:
            continue
        occupied.add(stem)
        unique.append(row)
    return unique


def prefix(row, tok):
    return list(
        tok.apply_chat_template(
            [{"role": "user", "content": prompt(row, False)}],
            tokenize=True,
            add_generation_prompt=True,
        )
    )


def with_votes(table, sets, teacher, tt):
    """Use the training teacher only as a diagnostic on current disagreements."""
    all_rows = []
    for name, arms in table.items():
        disagreements = {
            r["id"]
            for i, r in enumerate(arms["base"])
            if len({v[i]["pred"] for v in arms.values()}) > 1
        }
        sample = [r for r in sets[name] if r["id"] in disagreements]
        if sample:
            votes = score(teacher, tt, sample, "ABCD")
            all_rows.extend(
                dict(arm="teacher_disagreement", dataset=name, **r) for r in votes
            )
        for arm, rows in arms.items():
            all_rows.extend(dict(arm=arm, dataset=name, **r) for r in rows)
    return all_rows


def run():
    plan = config("week31_transfer")
    cfg = load_config(CFG / "medical_sft.yaml")
    legal = load_config(CFG / plan["legal_config"])
    if (
        legal.project.domain != "legal"
        or plan["legal_fit_split"] == plan["evaluation_split"]
    ):
        raise ValueError("Check legal split or domain")
    student, tok, data, _, sft = baseline()
    held = {row["id"] for row in data["train"]}
    with Path(cfg.data.corpus_path).open() as f:
        occupied = {
            key(json.loads(line)["Question"]) for i, line in enumerate(f) if i in held
        }
    occupied.update(key(r["question"]) for r in data["dev"])
    med = []
    for i, line in enumerate((MODELS / "medqa.jsonl").read_text().splitlines()):
        row = json.loads(line)
        med.append(
            dict(
                id=f"medqa/{i}",
                question=row["question"],
                option=row["options"],
                answer=row["answer_idx"],
            )
        )
    pools = {
        "medqa": med,
        "law": cmmlu(plan["legal_subjects"], plan["evaluation_split"]),
        "general": cmmlu(plan["general_subjects"], plan["evaluation_split"]),
    }
    sets = {k: clean(v, occupied) for k, v in pools.items()}
    fit = clean(cmmlu(plan["legal_subjects"], plan["legal_fit_split"]), occupied)
    labels = plan["answer_set"]
    ids = [tok.encode(k, add_special_tokens=False) for k in labels]
    if labels != "ABCD" or any(len(x) != 1 for x in ids):
        raise ValueError("Expected one token per option")
    opd = RUN / plan["medical_opd"] / "opd.safetensors"
    meta = json.loads((RESULTS / "week24_opd/week24_summary.json").read_text())
    if digest(opd) != meta["end_sha256"] or digest(sft) != meta["start_sha256"]:
        raise ValueError("Unexpected medical weights")
    del student
    student, tok = load_student(cfg)
    table = {k: {} for k in sets}
    for name, path in [("base", None), ("sft", sft), ("opd", opd)]:
        if path:
            student.load_weights(str(path), strict=False)
        for dataset, items in sets.items():
            rows = score(student, tok, items, labels)
            table[dataset][name] = rows
            print(
                name,
                dataset,
                len(rows),
                sum(r["gold"] == r["pred"] for r in rows),
                flush=True,
            )
    # Legal-only control starts from the base student with the same LoRA recipe.
    del student
    student, tok = load_student(cfg)
    training = [
        dict(
            id=r["id"],
            prefix=prefix(r, tok),
            answer=[ids[labels.index(r["answer"])][0], tok.eos_token_id],
        )
        for r in fit
    ]
    train_sft(student, cfg, training)
    save(student, RUN / "legal-sft.safetensors")
    table["law"]["legal_sft"] = score(student, tok, sets["law"], labels)
    teacher, tt = teacher_for("3B")
    history = train(
        student,
        tok,
        teacher,
        training,
        "reverse",
        1,
        legal.project.seed,
        plan["legal_cap"],
        0.00005,
    )
    save(student, RUN / "legal-opd.safetensors")
    table["law"]["legal_opd"] = score(student, tok, sets["law"], labels)
    all_rows = with_votes(table, sets, teacher, tt)
    stats = {}
    for dataset, arms in table.items():
        stats[dataset] = dict(raw=len(pools[dataset]), n=len(sets[dataset]), pairs={})
        for a, b in [
            ("base", "sft"),
            ("sft", "opd"),
            ("base", "opd"),
            ("base", "legal_sft"),
            ("legal_sft", "legal_opd"),
        ]:
            if b in arms:
                stats[dataset]["pairs"][a + "_to_" + b] = interval(arms[a], arms[b])
    write_rows(OUT / "predictions.jsonl", all_rows)
    write_json_atomic(
        OUT / "statistics.json",
        dict(
            sets=stats,
            legal_fit_ids=[x["id"] for x in fit],
            training=history,
            teacher_votes=sum(x["arm"] == "teacher_disagreement" for x in all_rows),
            human_reviews=0,
            legal_recipe="medical MLX optimizer and rank, legal labels and EOS",
            initialization_seed=cfg.project.seed,
            rollout_seed=legal.project.seed,
            option_projection="float32",
        ),
    )
    print("legal controls", [(k, v["after"]) for k, v in stats["law"]["pairs"].items()])


if __name__ == "__main__":
    run()
