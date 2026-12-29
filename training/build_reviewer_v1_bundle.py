"""Validate the complete catalog before emitting chat-only training splits."""
import json
import re
import sys
import tarfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
sys.path.insert(0, str(ROOT))
from data.generate_reviewer_v1 import generate


def base_family(row):
    return row["family_id"].removeprefix(row["language"] + "-")


def skeleton(src):
    src = re.sub(r"(?m)^\s*(?:# |//).*", "", src)
    return re.sub(r"\s+", "", re.sub(r"\w+", "_", src))


def apply_diff(before, diff):
    """Validate the single contiguous hunk emitted by the generator."""
    lines = before.splitlines(keepends=True)
    patch = diff.splitlines(keepends=True)
    header = re.fullmatch(r"@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@\n", patch[2])
    if not header:
        raise ValueError("invalid hunk")
    start, removed, new_start, added = (int(n or 1) for n in header.groups())
    index = start - 1
    old = [s[1:] for s in patch[3:] if s[0] in " -"]
    new = [s[1:] for s in patch[3:] if s[0] in " +"]
    if (start != new_start or len(old) != removed or len(new) != added
            or lines[index:index + removed] != old or any(s[0] not in " +-" for s in patch[3:])):
        raise ValueError("patch does not match source")
    return "".join(lines[:index] + new + lines[index + removed:])


def fingerprints(rows):
    keys = {k: set() for k in ("task_id", "family_id", "base_family", "exact", "skeleton")}
    for r in rows:
        if r["task_id"] in keys["task_id"]:
            raise ValueError("duplicate task")
        for key in ("task_id", "family_id"):
            keys[key].add(r[key])
        keys["base_family"].add(base_family(r))
        diff = r["diff_text"]
        before = r["context_code"]
        after = apply_diff(before, diff)
        keys["exact"].update((diff, before, after))
        keys["skeleton"].update((skeleton(before), skeleton(after)))
        keys["skeleton"].add(skeleton("\n".join(
            line for line in diff.splitlines()[2:] if not line.startswith("@@")
        )))
    return keys


def audit(train, held):
    a, b = fingerprints(train), fingerprints(held)
    overlap = {k: len(a[k] & b[k]) for k in a}
    if any(overlap.values()):
        raise ValueError(f"leakage {overlap}")
    return overlap


def read(split):
    rows = [json.loads(line) for line in (DATA / f"{split}_reviewer_v1.jsonl").read_text().splitlines()]
    expected = generate(split == "eval", validation=split == "val")
    if len(rows) != (1000 if split == "train" else 60) or sorted(rows, key=lambda r: r["task_id"]) != sorted(expected, key=lambda r: r["task_id"]):
        raise ValueError("unexpected catalog contents")
    return rows


def split_rows(rows):
    return rows, read("val")


def main():
    train, val = split_rows(read("train"))
    held = read("eval")
    rows = train + val
    patterns = {r["bug_class"] for r in held}
    if len(patterns) < 15 or patterns.intersection(r["bug_class"] for r in rows):
        raise ValueError("insufficient or overlapping eval bug classes")
    summary = dict(eval_overlap=audit(rows, held), val_overlap=audit(train, val),
                   eval_bug_classes=sorted(patterns),
                   eval=len(held), base_families=len({base_family(r) for r in rows}),
                   recovery=sum(len(r["messages"]) == 5 for r in rows))
    paths = []
    for split, records in [("train", train), ("val", val)]:
        summary[split] = dict(count=len(records), languages=Counter(r["language"] for r in records),
                              verdicts=Counter(r["expected_verdict"] for r in records))
        paths.append(DATA / f"reviewer_v1_{split}.jsonl")
        paths[-1].write_text("".join(json.dumps({"messages": r["messages"]}) + "\n" for r in records))
    paths.append(DATA / "reviewer_v1_summary.json")
    paths[-1].write_text(json.dumps(summary, indent=2) + "\n")
    bundle = ROOT / "dist/knurl_reviewer_v1_bundle.tar.gz"
    bundle.parent.mkdir(exist_ok=True)
    with tarfile.open(bundle, "w:gz") as archive:
        for p in paths:
            archive.add(p, arcname="data/" + p.name)
    print(summary)


if __name__ == "__main__":
    main()
