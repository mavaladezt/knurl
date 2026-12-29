"""Build family-disjoint SFT splits and audit the exact inputs and outputs."""

import hashlib
import json
import random
import re
import sys
import tarfile
from collections import Counter
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
sys.path.insert(0, str(ROOT))
from verifier.diff_sandbox import EXT, DiffTask, apply_patch, feedback, initial_messages


def skeleton(src):
    src = re.sub(
        r'//[^\n]*|#[^\n]*|/\*.*?\*/|""".*?"""|"(?:\\.|[^"\\])*"|\x27[^\x27\n]*\x27',
        " ",
        src,
        flags=re.DOTALL,
    )
    return "".join(re.findall(r"\S", re.sub(r"\w+", "_", src)))


def base_family(row):
    return row["family_id"].removeprefix(row["language"] + "-")


def fingerprints(rows):
    keys = {k: set() for k in (
        "task_id", "family_id", "base_family", "reference_patch", "exact", "skeleton"
    )}
    for row in rows:
        t = DiffTask.from_dict(row)
        if t.task_id in keys["task_id"]:
            raise ValueError("duplicate task")
        for k in ("task_id", "family_id"):
            value = row[k]
            if (
                not isinstance(value, str)
                or not value.strip()
                or value != value.strip()
            ):
                raise ValueError("invalid " + k)
            keys[k].add(value)
        keys["base_family"].add(base_family(row))
        keys["reference_patch"].add(t.reference_patch)
        fixed, r = apply_patch(t, t.reference_patch)
        if not fixed or not r.changed_lines or not t.test_code.strip():
            raise ValueError("invalid reference " + t.task_id)
        for body in (t.original_code, fixed):
            for k, value in (("exact", body.strip()), ("skeleton", skeleton(body))):
                if not value:
                    raise ValueError("empty " + k)
                keys[k].add(hashlib.sha256(value.encode()).hexdigest())
    return keys


def audit(train, held):
    a, b = fingerprints(train), fingerprints(held)
    overlap = {k: len(a[k] & b[k]) for k in a}
    if any(overlap.values()):
        raise ValueError(f"leakage {overlap}")
    return overlap


def read(split, count):
    rows = [
        json.loads(line)
        for line in (DATA / f"{split}_diff_v1.jsonl").read_text().splitlines()
    ]
    if Counter(r["language"] for r in rows) != {l: count for l in EXT}:
        raise ValueError("unexpected language counts")
    if split == "train":
        for row in rows:
            t = DiffTask.from_dict(row)
            messages = row["messages"]
            expected = initial_messages(t)
            if len(messages) == 5:
                failed = messages[2]["content"]
                _, r = apply_patch(t, failed)
                if not r.patch_error:
                    raise ValueError("missing recovery diagnostic")
                expected.extend(
                    [{"role": "assistant", "content": failed, "weight": 0}, feedback(r)]
                )
            if messages != expected + [
                {"role": "assistant", "content": t.reference_patch}
            ]:
                raise ValueError("inconsistent trajectory")
    return rows


def main():
    rows, held = read("train", 240), read("eval", 10)
    families = sorted({r["family_id"] for r in rows})
    if len(families) < 60 or len({r["family_id"] for r in held}) != 50:
        raise ValueError("unexpected families")
    rng = random.Random(42)
    bases = sorted({base_family(r) for r in rows})
    rng.shuffle(bases)
    val_ids = set(bases[:max(1, round(len(bases) * 0.05))])
    rng.shuffle(rows)
    train = [r for r in rows if base_family(r) not in val_ids]
    val = [r for r in rows if base_family(r) in val_ids]
    summary = {
        "eval_overlap": audit(rows, held),
        "val_overlap": audit(train, val),
        "eval": len(held),
        "families": len(families),
        "recovery": sum(len(r["messages"]) == 5 for r in rows),
    }
    compression = {
        split: median(len(r["original_code"]) / len(r["reference_patch"]) for r in records)
        for split, records in (("train", train), ("val", val), ("eval", held))
    }
    if min(compression.values()) < 20:
        raise ValueError(f"low reference compression {compression}")
    summary["median_compression"] = compression
    paths = []
    for split, records in [("train", train), ("val", val)]:
        summary[split] = {
            "count": len(records),
            "languages": Counter(r["language"] for r in records),
            "families": len({r["family_id"] for r in records}),
        }
        paths.append(DATA / f"diff_v1_{split}.jsonl")
        paths[-1].write_text(
            "".join(json.dumps({"messages": r["messages"]}) + "\n" for r in records)
        )
    paths.append(DATA / "diff_v1_summary.json")
    paths[-1].write_text(json.dumps(summary, indent=2) + "\n")
    bundle = ROOT / "dist/knurl_diff_v1_bundle.tar.gz"
    bundle.parent.mkdir(exist_ok=True)
    with tarfile.open(bundle, "w:gz") as archive:
        for p in paths:
            archive.add(p, arcname="data/" + p.name)
    print(summary)


if __name__ == "__main__":
    main()
