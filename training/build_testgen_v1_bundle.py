"""Audit against a freshly generated catalog before writing chat-only SFT splits."""

import hashlib
import json
import random
import re
import sys
import tarfile
from collections import Counter
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
sys.path.insert(0, str(ROOT))
from data.generate_testgen_v1 import generate
from verifier.testgen_sandbox import EXT


def base_family(row):
    return row["family_id"].removeprefix(row["language"] + "-")


def skeleton(src):
    return re.sub(r"\s+", "", re.sub(r"\w+", "_", src))


@lru_cache(None)
def catalog():
    rows = {}
    formulas = {}
    rng = random.Random(401)
    probes = [[], *[[x] for x in range(-12, 13)], *[[x] * 6 for x in range(-12, 13)]]
    probes.extend(
        [rng.choices(range(-15, 16), k=rng.randrange(2, 13)) for _ in range(500)]
    )
    for held in (False, True):
        for r in generate(held):
            key = r["task_id"].split("-", 1)[1]
            if r["language"] == "python":
                # Execute only trusted generator output. No JSONL code is evaluated.
                ns = {}
                exec(r["reference_code"], ns)  # noqa: S102 - freshly generated trusted templates
                fn = (
                    getattr(ns["Ledger"], key.replace("-", "_"))
                    if "Ledger" in ns
                    else ns[key.replace("-", "_")]
                )
                signature = [fn(xs) for xs in probes]
                formulas[key] = hashlib.sha256(
                    json.dumps(signature).encode()
                ).hexdigest()
            rows[r["task_id"]] = (held, r)
    return rows, formulas


def fingerprints(rows):
    known, formulas = catalog()
    keys = {
        k: set()
        for k in (
            "task_id",
            "family_id",
            "base_family",
            "exact",
            "skeleton",
            "formula_semantics",
        )
    }
    for r in rows:
        tid = r["task_id"]
        if tid in keys["task_id"] or tid not in known or known[tid][1] != r:
            raise ValueError("duplicate or unrecognized task " + tid)
        for k in ("task_id", "family_id"):
            keys[k].add(r[k])
        keys["base_family"].add(base_family(r))
        keys["exact"].add(r["reference_code"])
        keys["skeleton"].add(skeleton(r["reference_code"]))
        keys["formula_semantics"].add(formulas[tid.split("-", 1)[1]])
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
        for line in (DATA / f"{split}_testgen_v1.jsonl").read_text().splitlines()
    ]
    expected = {k for k, (held, _) in catalog()[0].items() if held == (split == "eval")}
    if {r["task_id"] for r in rows} != expected or Counter(
        r["language"] for r in rows
    ) != {lang: count for lang in EXT}:
        raise ValueError("unexpected dataset membership")
    return rows


def main():
    rows, held = read("train", 250), read("eval", 10)
    families = {r["family_id"] for r in rows}
    bases = {base_family(r) for r in rows}
    rng = random.Random(42)
    rng.shuffle(rows)
    # Keep structurally identical reducers together, including across languages.
    val_ids = {
        "band_first",
        "prefix_peak",
        "outlier_roll",
        "offset_energy",
        "band_weighted",
        "debt_peak",
    }
    train = [r for r in rows if base_family(r) not in val_ids]
    val = [r for r in rows if base_family(r) in val_ids]
    summary = {
        "eval_overlap": audit(rows, held),
        "val_overlap": audit(train, val),
        "eval": len(held),
        "families": len(families),
        "base_families": len(bases),
        "recovery": sum(len(r["messages"]) == 5 for r in rows),
    }
    paths = []
    for split, records in [("train", train), ("val", val)]:
        summary[split] = {
            "count": len(records),
            "languages": Counter(r["language"] for r in records),
            "families": len({r["family_id"] for r in records}),
        }
        paths.append(DATA / f"testgen_v1_{split}.jsonl")
        paths[-1].write_text(
            "".join(json.dumps({"messages": r["messages"]}) + "\n" for r in records)
        )
    paths.append(DATA / "testgen_v1_summary.json")
    paths[-1].write_text(json.dumps(summary, indent=2) + "\n")
    bundle = ROOT / "dist/knurl_testgen_v1_bundle.tar.gz"
    bundle.parent.mkdir(exist_ok=True)
    with tarfile.open(bundle, "w:gz") as archive:
        for p in paths:
            archive.add(p, arcname="data/" + p.name)
    print(summary)


if __name__ == "__main__":
    main()
