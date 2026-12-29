"""Package the audited Rattle splits. Preview bundles require explicit opt-in."""

import argparse
import json
import random
import re
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.generate_rattle_v2_extra import (
    DATA, EXTRA, audit, baseline, code_keys, disjoint, fingerprints, read,
)

BUNDLE = ROOT / "dist/knurl_rattle_v2_bundle.tar.gz"
CONTEXT = re.compile(r"### File `modules/.*?\n```rattle\n(.*?)\n```\n\n", re.S)


def build(extra, base):
    summary = audit(extra, base)
    original, val, held = base
    protected = fingerprints(held)
    validation = fingerprints(val)
    disjoint(validation, protected)
    train = extra.copy()
    # The v1 audit checked exact files only. Remove colliding context modules
    # before deciding whether the task itself needs to be excluded.
    blocked = validation | protected

    def keep(match):
        return "" if code_keys(match[1]) & blocked else match[0]

    for row in original:
        if row["long_context"]:
            messages = row["messages"].copy()
            content = CONTEXT.sub(keep, messages[1]["content"])
            messages[1] = dict(messages[1], content=content)
            row = dict(row, messages=messages, long_context="### File " in content)
        if not fingerprints([row]) & blocked:
            train.append(row)
    random.Random(42).shuffle(train)
    keys = fingerprints(train)
    disjoint(keys, protected)
    disjoint(keys, validation)
    report = {
        "extra": summary,
        "excluded_v1": len(original) + len(extra) - len(train),
        "eval_overlap": 0, "validation_overlap": 0,
    }
    for name, rows in (("train", train), ("val", val)):
        report[name] = {"count": len(rows), "families": len({r["family_id"] for r in rows})}
    return train, val, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    train, val, report = build(read(EXTRA), baseline())
    if not args.preview and not report["extra"]["verified"]:
        parser.error("run generate_rattle_v2_extra.py --verify or specify --preview")
    paths = []
    for split, rows in (("train", train), ("val", val)):
        path = DATA / f"rattle_v2_{split}.jsonl"
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        paths.append(path)
    paths.append(DATA / "rattle_v2_summary.json")
    paths[-1].write_text(json.dumps(report, indent=2) + "\n")
    BUNDLE.parent.mkdir(exist_ok=True)
    with tarfile.open(BUNDLE, "w:gz") as archive:
        for path in paths:
            archive.add(path, arcname="data/" + path.name)
    print(paths[-1].read_text())


if __name__ == "__main__":
    main()
