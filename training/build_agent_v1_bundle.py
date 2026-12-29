"""Audit and package verified Knurl-Agent-14B trajectories for multi-turn SFT."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import tarfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
sys.path.insert(0, str(ROOT))

from data.generate_agent_v1 import EVAL, TRAIN, project

SEED = 42


def read_rows(path: Path, count: int) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    for row in rows:
        for key in ("task_id", "family"):
            value = row[key]
            if not isinstance(value, str) or not value or value != value.strip():
                raise ValueError(f"{path}: invalid {key}")
    if len(rows) != count or len({r["task_id"] for r in rows}) != count:
        raise ValueError(f"{path}: expected {count} unique tasks")
    return rows


def fingerprints(files: dict[str, str]) -> set[str]:
    """Hash individual file bodies independently of their path."""
    if not isinstance(files, dict) or "test_report.py" not in files:
        raise ValueError("Missing project files")
    result = set()
    for body in files.values():
        if not isinstance(body, str) or not body.strip():
            raise ValueError("Invalid project file content")
        result.add(hashlib.sha256(body.strip().encode()).hexdigest())
    return result


def training_fingerprints(rows: list[dict]) -> set[str]:
    # Replay records omit initial files, including tests never read during recovery.
    # Reconstruct them only for trajectories matching the original project and plan.
    specs = {spec.split()[0]: spec for spec in TRAIN.splitlines()}
    result = set()
    for row in rows:
        family = row["family"]
        variant = int(row["task_id"].rsplit("_", 1)[1])
        if family not in specs or not 0 <= variant < 10:
            raise ValueError(f"Unknown training project {row['task_id']}")
        task, plan, _ = project(specs[family], variant, "train", variant % 3)
        messages = row["messages"]
        roles = ["system", "user"] + ["assistant", "tool"] * len(plan)
        if (row["task_id"] != task.task_id
                or [m["role"] for m in messages] != roles
                or messages[1]["content"] != task.description
                or [m["content"] for m in messages[2::2]] != plan
                or messages[-1]["name"] != "finish"
                or not messages[-3]["content"].strip().endswith("OK")):
            raise ValueError(f"Unexpected trajectory for {task.task_id}")
        for message in messages[3::2]:
            if message["name"] == "read_file" and message["content"] != task.files["test_report.py"]:
                raise ValueError(f"Test file mismatch for {task.task_id}")
        if "files" in row and row["files"] != task.files:
            raise ValueError(f"Project file mismatch for {task.task_id}")
        result.update(fingerprints(task.files))
    return result


def audit(rows: list[dict], held: list[dict]) -> dict:
    families = Counter(r["family"] for r in rows)
    held_families = {r["family"] for r in held}
    if len(families) != 40 or set(families.values()) != {10} or len(held_families) != 30:
        raise ValueError("Expected 40 training families of 10 and 30 held-out families")
    train_files = training_fingerprints(rows)
    eval_files = set().union(*(fingerprints(r["files"]) for r in held))
    overlaps = {
        "families": len(set(families) & held_families),
        "task_ids": len({r["task_id"] for r in rows} & {r["task_id"] for r in held}),
        "file_fingerprints": len(train_files & eval_files),
    }
    if any(overlaps.values()):
        raise ValueError(f"Eval overlap detected: {overlaps}")
    # Missing files or renamed projects would otherwise silently reduce audit coverage.
    by_id = {r["task_id"]: r for r in held}
    for index, spec in enumerate(EVAL.splitlines()):
        task, _, _ = project(spec, index % 10, "eval", index % 3)
        row = by_id.get(task.task_id)
        if not row or row["family"] != task.family or row["files"] != task.files:
            raise ValueError(f"Missing or inconsistent eval project {task.task_id}")
    return {"eval_overlaps": overlaps, "source_file_fingerprints": len(train_files),
            "eval_file_fingerprints": len(eval_files)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-jsonl", type=Path, default=DATA / "train_agent_v1.jsonl")
    args = parser.parse_args()
    rows = read_rows(args.train_jsonl, 400)
    held = read_rows(DATA / "eval_agent_v1.jsonl", 30)
    report = audit(rows, held)

    rng = random.Random(SEED)
    families = {r["family"] for r in rows}
    val_families = set(rng.sample(sorted(families), 2))
    train = [r for r in rows if r["family"] not in val_families]
    val = [r for r in rows if r["family"] in val_families]
    rng.shuffle(train)
    summary = {
        "seed": SEED, "train_rows": len(train), "val_rows": len(val), "eval_rows": len(held),
        "train_families": sorted(families - val_families), "val_families": sorted(val_families),
        "leakage_audit": report,
    }
    paths = [ROOT / "training/train_specialist_lora.py"]
    for split, subset in (("train", train), ("val", val)):
        path = DATA / f"agent_v1_{split}.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in subset), encoding="utf-8")
        paths.append(path)
    summary_path = DATA / "agent_v1_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    paths.append(summary_path)
    bundle = ROOT / "dist/knurl_agent_v1_bundle.tar.gz"
    bundle.parent.mkdir(exist_ok=True)
    with tarfile.open(bundle, "w:gz") as archive:
        for path in paths:
            archive.add(path, arcname=path.name)
    print(f"Wrote {bundle} ({len(train)} train, {len(val)} val, zero eval overlaps)")


if __name__ == "__main__":
    main()
