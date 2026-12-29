#!/usr/bin/env python3
"""Build JVM R2. Execute model code only on an isolated, disposable worker."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "data")]
from scripts.audit_r2_bundle import audit_bundle, load_bundle, normalize_skeleton
from jvm_r2_lib import core, hard, heldout, systems
from jvm_r2_lib.stock import PER_LANG, cached, clean, generate, passed

TARGET = ROOT / "dist/knurl_jvm_r2_bundle.tar.gz"
LANGS = ("java", "kotlin")


def skeleton(row):
    return normalize_skeleton(row["messages"][-1]["content"], "jvm")


def prompt(row):
    return " ".join(" ".join(m["content"].split()) for m in row["messages"] if m["role"] == "user")


def replay():
    train, val = load_bundle(ROOT / "dist/knurl_jvm_v1_bundle.tar.gz")
    counts, families, languages = Counter(), Counter(), Counter()
    seen, rows = set(), []
    rng = random.Random(2026)
    for split, group in (("train", train), ("val", val)):
        rng.shuffle(group)
        for r in group:
            lang, family = r["lang"], r["family_id"]
            if languages[lang] >= 320 or not clean(r):
                continue
            key, shape = prompt(r), skeleton(r)
            if key in seen or counts[shape] >= 11 or families[family] >= 28:
                continue
            rows.append(dict(r, family=family, source="replay", v1_split=split))
            seen.add(key)
            languages[lang] += 1
            counts[shape] += 1
            families[family] += 1
    if languages != Counter(java=320, kotlin=320):
        raise ValueError(f"Insufficient clean v1 replay: {languages}")
    return rows


def catalog():
    stock = [*core.tasks(), *systems.tasks()]
    authored, val = list(hard.tasks()), list(heldout.tasks())
    all_tasks = stock + authored + val
    if len(stock) < 680 or len({t.family for t in stock}) < 40:
        raise ValueError("Stock catalog too small")
    if len({t.family for t in val}) != 10 or {t.family for t in val} & {t.family for t in stock+authored}:
        raise ValueError("Invalid holdout")
    for group, n in ((authored, 96), (val, 64)):
        if Counter(t.lang for t in group) != Counter(java=n, kotlin=n):
            raise ValueError("Unbalanced authored split")
    if len(set(t.key for t in all_tasks)) != len(all_tasks):
        raise ValueError("Duplicate task ID")
    rows = [t.row("reference") for t in all_tasks]
    if len(set(map(prompt, rows))) != len(rows):
        raise ValueError("Duplicate task prompt")
    for task, row in zip(all_tasks, rows):
        if not clean(row) or not task.tests.strip() or not task.solution.strip():
            raise ValueError(task.key)
    # Round robin by variant, pairing languages even with a small --limit.
    stock.sort(key=lambda t: (t.index, t.family, t.lang))
    return stock, authored, val


def available():
    result = set()
    local = Path.home()/".local/jvm"
    for lang, binary, sub in (("java", "javac", "jdk21"), ("kotlin", "kotlinc", "kotlinc")):
        path = local/sub/"bin"/binary
        cmd = str(path) if path.exists() else shutil.which(binary)
        if cmd and subprocess.run([cmd, "-version"], capture_output=True).returncode == 0:
            result.add(lang)
        else:
            print(f"SKIP {lang}: {binary} unavailable or unusable")
    return result


def verify_all(pairs, workers):
    def check(pair):
        task, row = pair
        res = task.verify(row["messages"][-1]["content"])
        if not passed(res):
            raise ValueError(f"{task.key}: {res.to_dict()}")
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(check, pairs))
    print(f"Strict compilation and execution passed for {len(pairs)} tasks")


def assemble(args, stock, authored, val):
    out = args.out or TARGET
    if args.dry_run and out.resolve() == TARGET.resolve():
        raise ValueError("Dry run requires a separate --out archive")
    if not out.name.endswith(".tar.gz"):
        raise ValueError("Expected .tar.gz output")
    records = {} if args.dry_run else cached(args.cache, stock)
    train = replay()
    print("Replay by v1 split", Counter(r["v1_split"] for r in train))
    pairs = [(t, t.row("hard")) for t in authored]
    train.extend(r for _, r in pairs)
    validation = [t.row("heldout") for t in val]
    pairs.extend(zip(val, validation))
    shapes = Counter(map(skeleton, train))
    chosen = Counter()

    def include(t, row):
        shape = skeleton(row)
        if chosen[t.lang] >= PER_LANG or not clean(row) or shapes[shape] >= 15:
            return
        shapes[shape] += 1
        chosen[t.lang] += 1
        train.append(row)
        pairs.append((t, row))

    failed = []
    for t in stock:
        if args.dry_run:
            include(t, t.row("dry_run_reference"))
        elif t.key in records:
            record = records[t.key]
            if record["answer"] is None:
                failed.append(t)
                continue
            row = t.row("stock", record["answer"])
            row.update(model=record["model"], repaired=record["repaired"], samples=record["samples"])
            include(t, row)
    if not args.dry_run and sum(chosen.values()) < 200:
        raise ValueError(f"Need 200 eligible Stock answers total, found {chosen}")
    for t in failed:
        include(t, t.row("authored_cleanroom_fallback"))
    if any(chosen[lang] != PER_LANG for lang in LANGS):
        raise ValueError(f"Need {PER_LANG} eligible answers per language, found {chosen}")
    if len(set(map(prompt, train+validation))) != 1408:
        raise ValueError("Repeated prompt")
    if max(Counter(r["family"] for r in train).values()) > 57:
        raise ValueError("Family exceeds 4.5%")
    if not args.dry_run:
        verify_all(pairs, args.workers)
    random.Random(21).shuffle(train)
    out.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        pending = Path(tmp)/out.name
        with tarfile.open(pending, "w:gz") as archive:
            for split, rows in (("train", train), ("val", validation)):
                print(split, Counter(r["source"] for r in rows), Counter(r["lang"] for r in rows))
                data = "".join(json.dumps(r, ensure_ascii=False)+"\n" for r in rows).encode()
                entry = tarfile.TarInfo(f"jvm_r2_{split}.jsonl")
                entry.size = len(data)
                archive.addfile(entry, io.BytesIO(data))
            archive.add(ROOT/"training/train_specialist_lora.py", "train_specialist_lora.py")
        if audit_bundle(pending, "jvm"):
            raise ValueError("Audit failed")
        pending.replace(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    for flag in ("self-test", "generate-stock", "assemble"):
        mode.add_argument("--"+flag, action="store_true")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--cache", type=Path, default=ROOT/"data/jvm_r2_stock.jsonl")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--early-stop", action="store_true",
                        help="Stop generation at 239 verified answers per language")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--base-url", default="http://127.0.0.1:8090/v1")
    parser.add_argument("--dry-run", action="store_true", help="Use labeled authored substitutes for Stock")
    args = parser.parse_args()
    if args.workers < 1 or (args.limit is not None and args.limit < 1):
        parser.error("Expected positive workers and limit")
    if args.dry_run and not args.assemble:
        parser.error("--dry-run requires --assemble")
    stock, authored, val = catalog()
    print(f"Catalog: {len(stock)} Stock prompts in {len(set(t.family for t in stock))} families, "
          f"{len(authored)} hard, {len(val)} held out")
    if args.self_test:
        print("Replay:", len(replay()))
        langs = available()
        pairs = [(t, t.row("reference")) for t in stock+authored+val if t.lang in langs]
        if pairs:
            verify_all(pairs, args.workers)
        print("Structural checks passed. JVM tasks skipped:", len(stock+authored+val)-len(pairs))
    elif args.generate_stock:
        if available() != set(LANGS):
            parser.error("Generation needs JDK 21 and Kotlin 2.1")
        generate(stock, args)
    else:
        assemble(args, stock, authored, val)


if __name__ == "__main__":
    main()
