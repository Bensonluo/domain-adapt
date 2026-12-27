"""Fetch public experiment inputs into the ignored local model cache."""

import argparse
import hashlib
import json
import shutil
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "models" / "adaptstack"


def fetch(url, dest, digest=None):
    if dest.exists():
        if dest.name == "medqa.jsonl":
            rows = [json.loads(line) for line in dest.read_text().splitlines()]
            if len(rows) != 1273:
                raise ValueError("Check existing MedQA test split")
        if digest and sha(dest) != digest:
            raise ValueError(f"Check existing copy of {dest.name}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".partial")
    cache = (
        Path.home() / ".cache/huggingface/hub" / ("models--Qwen--" + dest.parent.name)
    )
    match = next(
        (
            p
            for p in cache.glob("snapshots/*/" + dest.name)
            if digest and p.is_file() and sha(p) == digest
        ),
        None,
    )
    if match:
        shutil.copyfile(match, tmp)
    else:
        with urllib.request.urlopen(url, timeout=90) as source, tmp.open("wb") as out:
            shutil.copyfileobj(source, out, 1024 * 1024)
    if digest and sha(tmp) != digest:
        raise ValueError(f"Checksum mismatch for {dest.name}")
    if dest.suffix == ".json":
        json.loads(tmp.read_text())
    if dest.name == "medqa.jsonl":
        rows = [json.loads(line) for line in tmp.read_text().splitlines()]
        if len(rows) != 1273:
            raise ValueError("Incomplete MedQA test split")
    tmp.replace(dest)
    print(dest.name, dest.stat().st_size, flush=True)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("target", choices=["1.5B", "3B", "cmb", "medqa"])
    target = parser.parse_args().target
    if target == "medqa":
        fetch(
            "https://huggingface.co/datasets/GBaker/MedQA-USMLE-4-options/resolve/main/"
            "phrases_no_exclude_test.jsonl?download=true",
            ROOT / "medqa.jsonl",
        )
    elif target == "cmb":
        fetch(
            "https://huggingface.co/datasets/FreedomIntelligence/CMB/resolve/main/"
            "CMB-Exam/CMB-val/CMB-val-merge.json",
            ROOT / "cmb.json",
        )
    else:
        name = f"Qwen2.5-{target}-Instruct"
        url = f"https://modelscope.cn/api/v1/models/Qwen/{name}/repo"
        with urllib.request.urlopen(
            url + "/files?Revision=master", timeout=30
        ) as source:
            files = json.load(source)["Data"]["Files"]
        for item in files:
            file = item["Name"]
            if file.endswith((".safetensors", ".json", ".txt")) and "/" not in file:
                fetch(
                    url + "?Revision=master&FilePath=" + file,
                    ROOT / name / file,
                    item["Sha256"],
                )
