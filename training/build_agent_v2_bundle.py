"""Reconstruct and replay every v2 conversation before splitting and packaging."""
from __future__ import annotations

import json
import random
import re
import sys
import tarfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.generate_agent_v2 import DATA, SOURCE, audit, projects, replay
from training.build_agent_v1_bundle import read_rows

SEED = 42
BUNDLE = ROOT / "dist/knurl_agent_v2_bundle.tar.gz"


def normalized(row):
    messages = []
    for message in row["messages"]:
        if message["role"] == "tool" and message["name"] == "run_tests":
            content = re.sub(r"(?m)^(Ran \d+ tests? in )\d+\.\d+s$", r"\g<1><time>s", message["content"])
            message = dict(message, content=content)
        messages.append(message)
    return dict(row, messages=messages)


def verify(row, item):
    task, plan, _ = item
    # Exact equality with the single-block plan also rejects raw JSON and extra turns.
    if row["messages"][2::2] != [dict(role="assistant", content=call) for call in plan]:
        raise ValueError(f"Unexpected assistant turn for {task.task_id}")
    if normalized(row) != normalized(replay(item)):
        raise ValueError(f"Replay mismatch for {task.task_id}")


def main():
    items = projects()
    rows = read_rows(SOURCE, len(items))
    held = read_rows(DATA / "eval_agent_v1.jsonl", 30)
    report = audit(items, held)
    by_id = {task.task_id: (task, plan, kind) for task, plan, kind in items}
    if set(by_id) != {row["task_id"] for row in rows}:
        raise ValueError("Unexpected task IDs")
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(verify, rows, (by_id[row["task_id"]] for row in rows)))

    rng = random.Random(SEED)
    families = {row["family"] for row in rows}
    reserved = set(rng.sample(sorted(families), 5))
    train = [r for r in rows if r["family"] not in reserved]
    val = [r for r in rows if r["family"] in reserved]
    rng.shuffle(train)
    summary = dict(seed=SEED, train_rows=len(train), val_rows=len(val), eval_rows=len(held),
                   train_families=sorted(families - reserved), val_families=sorted(reserved),
                   leakage_audit=report, verified_rows=len(rows),
                   archetypes=Counter(r["archetype"] for r in rows),
                   assistant_turns=sum(len(r["messages"][2::2]) for r in rows),
                   calls_per_trajectory=Counter(len(r["messages"][2::2]) for r in rows))
    paths = [ROOT / "training/train_specialist_lora.py"]
    for split, subset in (("train", train), ("val", val)):
        path = DATA / f"agent_v2_{split}.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in subset), encoding="utf8")
        paths.append(path)
    summary_path = DATA / "agent_v2_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf8")
    paths.append(summary_path)
    BUNDLE.parent.mkdir(exist_ok=True)
    with tarfile.open(BUNDLE, "w:gz") as archive:
        for path in paths:
            archive.add(path, arcname=path.name)
    print(f"Wrote {BUNDLE} ({len(train)} train, {len(val)} val, zero eval overlaps)")


if __name__ == "__main__":
    main()
