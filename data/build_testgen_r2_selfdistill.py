"""Build TestGen R2. Run Stock and cache verification only on isolated workers."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
import re
import sys
import tarfile
import tempfile
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.audit_r2_bundle import (
    FORBIDDEN_SUBSTRINGS, audit_bundle, load_bundle, normalize_skeleton,
)
from verifier.testgen_sandbox import (
    Mutant, TestGenTask, feedback, initial_messages, verify_testgen_candidate,
)

MODEL = "Qwen3.5-9B-Q8_0"
TARGET = ROOT / "dist/knurl_testgen_r2_bundle.tar.gz"
CACHE = ROOT / "data/testgen_r2_stock.jsonl"


def catalog():
    from data.testgen_r2_lib import hard, stock_a, stock_b, validation

    owners, codes, ids = {}, set(), set()
    groups = {}
    for kind, sources, size, families in [
        ("stock", (stock_a, stock_b), 640, 40),
        ("hard", (hard,), 192, 12),
        ("val", (validation,), 128, 10),
    ]:
        tasks = []
        for source in sources:
            for family, variant, desc, code, edits, tests in source.tasks():
                uid = f"{family}-{variant}"
                if owners.setdefault(family, kind) != kind or uid in ids or code in codes:
                    raise ValueError(f"duplicate or leaking task: {uid}")
                ids.add(uid)
                codes.add(code)
                mutants = [Mutant(str(i), bug, code.replace(old, new, 1))
                           for i, (old, new, bug) in enumerate(edits)]
                if len(mutants) != 3 or len({code, *(m.code for m in mutants)}) != 4:
                    raise ValueError(f"invalid edits: {uid}")
                for impl in [code, *(m.code for m in mutants)]:
                    compile(impl, "solution.py", "exec")
                tasks.append(TestGenTask(
                    uid, family, "python", desc + " Return a complete pytest file.",
                    "solution.py", code, mutants, "# Write the entire test_solution.py here",
                    tests.strip(), kind,
                ))
        if len(tasks) != size or len({t.family_id for t in tasks}) != families:
            raise ValueError(f"wrong {kind} inventory")
        random.Random(2026).shuffle(tasks)
        groups[kind] = tasks
    return groups


def clean(messages):
    return (sum(len(m["content"]) for m in messages) <= 12288
            and not any(word in m["content"].lower()
                        for m in messages for word in FORBIDDEN_SUBSTRINGS))


def answer(t):
    return "```python\n" + t.reference_tests + "\n```"


def row(t, raw, source):
    messages = initial_messages(t) + [{"role": "assistant", "content": raw}]
    if not clean(messages):
        raise ValueError(f"invalid chat: {t.task_id}")
    return dict(task_id=t.task_id, family=t.family_id, source=source, messages=messages)


def skeleton(r):
    return normalize_skeleton(r["messages"][-1]["content"], "testgen")


def replay():
    rows, _ = load_bundle(ROOT / "dist/knurl_testgen_v1_bundle.tar.gz")
    families, shapes, seen = Counter(), Counter(), set()
    result = []
    for r in rows:
        msgs = r["messages"]
        if not clean(msgs):
            continue
        key = tuple(" ".join(m["content"].split()) for m in msgs[1:])
        name = msgs[1]["content"].split()[1]
        family = re.sub(r"_?\d+$", "", re.sub(r"(?<!^)([A-Z])", r"_\1", name)).lower()
        shape = skeleton(r)
        if key in seen or families[family] >= 17 or shapes[shape] >= 6:
            continue
        seen.add(key)
        families[family] += 1
        shapes[shape] += 1
        result.append(dict(messages=msgs, family=family, source="v1"))
        if len(result) == 384:
            print(f"Replay maxima: family={max(families.values())}, skeleton={max(shapes.values())}")
            return result
    raise ValueError("insufficient eligible replay")


def check(t, raw):
    result = verify_testgen_candidate(t, raw, timeout=15, reject_load_errors=True)
    if result.infra_error:
        if "timed out" in result.infra_error:
            return {"role": "user", "content": "The suite timed out. Return a bounded test file."}
        raise RuntimeError(f"{t.task_id}: {result.infra_error}")
    if result.tests_pass and result.ref_pass and result.mutants_killed >= 3:
        if clean(initial_messages(t) + [{"content": raw}]):
            return None
        return {"role": "user", "content": "Return a shorter, self-contained test file."}
    return feedback(result)


def require_pass(pair):
    t, raw = pair
    failure = check(t, raw)
    if failure:
        raise ValueError(f"{t.task_id}: {failure['content']}")


def verify(pairs, workers):
    with ThreadPoolExecutor(workers) as pool:
        for n, _ in enumerate(pool.map(require_pass, pairs), 1):
            if n % 100 == 0:
                print(f"Verified {n}", flush=True)
    print(f"{len(pairs)} suites passed, {3*len(pairs)} mutants killed")


def fingerprint(t):
    return hashlib.sha256(json.dumps(asdict(t), sort_keys=True).encode()).hexdigest()


def read_cache(path, tasks, *, resume=False):
    lookup = {t.task_id: fingerprint(t) for t in tasks}
    entries = {}
    if path.exists():
        # A stopped worker may have left a partial final record. Never discard
        # a complete line or silently skip malformed records in the middle.
        content = path.read_bytes()
        if resume and content and not content.endswith(b"\n"):
            end = content.rfind(b"\n") + 1
            try:
                json.loads(content[end:])
            except (UnicodeDecodeError, json.JSONDecodeError):
                if not content[end:].startswith(b'{"task_id":'):
                    raise
                with path.open("r+b") as stream:
                    stream.truncate(end)
                content = content[:end]
            else:
                with path.open("ab") as stream:
                    stream.write(b"\n")
        for line in content.splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            uid = item["task_id"]
            if (item["model"] == MODEL and uid in lookup
                    and item["digest"] == lookup[uid]
                    and type(item.get("attempts")) is int and 1 <= item["attempts"] <= 8
                    and "answer" in item):
                entries[uid] = item
    return entries


def sample(url, messages):
    payload = dict(model=MODEL, messages=messages, temperature=0.7, top_p=0.95,
                   max_tokens=3072, chat_template_kwargs={"enable_thinking": False})
    request = urllib.request.Request(url.rstrip("/") + "/chat/completions",
                                     json.dumps(payload).encode(),
                                     {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=300) as response:
        data = json.load(response)
    if data.get("model", MODEL) != MODEL:
        raise ValueError("serve Stock under the exact model alias " + MODEL)
    return data["choices"][0]["message"]["content"].strip()


def distill(t, url):
    prompt = initial_messages(t)
    repair = None
    winner = None
    for n in range(1, 3):
        raw = sample(url, prompt)
        failure = check(t, raw)
        if failure is None:
            winner = raw
            break
        if repair is None:
            repair = prompt + [{"role": "assistant", "content": raw}, failure]
    repaired = False
    if not winner:
        raw = sample(url, repair)
        if check(t, raw) is None:
            winner, repaired = raw, True
    return dict(task_id=t.task_id, digest=fingerprint(t), model=MODEL,
                attempts=n, repaired=repaired, answer=winner)


def generate(tasks, args):
    path = args.out or CACHE
    done = read_cache(path, tasks, resume=True)
    # Stable round-robin over the seeded catalog, including resumed tasks.
    rounds = Counter()

    def family_round(task):
        rounds[task.family_id] += 1
        return rounds[task.family_id]

    pending = [t for t in sorted(tasks, key=family_round) if t.task_id not in done][:args.limit]
    passed = sum(bool(d["answer"]) for d in done.values())
    with path.open("a") as stream, ThreadPoolExecutor(args.workers) as pool:
        while pending:
            budget = 414 - passed if getattr(args, "early_stop", False) else len(pending)
            if budget <= 0:
                break
            jobs = [pool.submit(distill, t, args.base_url) for t in pending[:budget]]
            pending = pending[budget:]
            try:
                for job in as_completed(jobs):
                    item = job.result()
                    print(json.dumps(item), file=stream, flush=True)
                    done[item["task_id"]] = item
                    passed += bool(item["answer"])
                    print(f"{len(done)} cached, {passed} passed", flush=True)
            finally:
                for job in jobs:
                    job.cancel()


def assemble(groups, args):
    target = args.out or TARGET
    if args.dry_run and (not args.out or target.resolve() == TARGET.resolve()):
        raise ValueError("dry runs require a separate --out path")
    train = replay()
    hard = groups["hard"]
    val = groups["val"]
    train.extend(row(t, answer(t), "hard") for t in hard)
    validation = [row(t, answer(t), "validation") for t in val]
    shapes = Counter(map(skeleton, train))
    cache = {} if args.dry_run else read_cache(args.cache, groups["stock"])
    pairs = [(t, answer(t)) for t in hard + val]
    failed = []
    verified = 0
    for t in groups["stock"]:
        item = cache.get(t.task_id, {})
        raw = answer(t) if args.dry_run else item.get("answer")
        if not raw:
            if item:
                failed.append(t)
            continue
        candidate = row(t, raw, "dry_run_reference" if args.dry_run else "stock")
        shape = skeleton(candidate)
        if shapes[shape] >= 11:
            continue
        shapes[shape] += 1
        if not args.dry_run:
            verified += 1
            candidate.update(model=MODEL, repaired=item["repaired"])
        train.append(candidate)
        pairs.append((t, raw))
        if len(train) == 960:
            break
    if not args.dry_run and verified < 140:
        raise ValueError(f"only {verified}/384 eligible Stock completions, need at least 140")
    for t in failed:
        if len(train) == 960:
            break
        raw = answer(t)
        candidate = row(t, raw, "authored_cleanroom_fallback")
        shape = skeleton(candidate)
        if shapes[shape] >= 11:
            continue
        shapes[shape] += 1
        train.append(candidate)
        pairs.append((t, raw))
    if len(train) != 960:
        raise ValueError(f"only {len(train)-576}/384 eligible Stock completions")
    if not args.dry_run:
        verify(pairs, args.workers)
    random.Random(42).shuffle(train)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        archive = Path(tmp) / "candidate.tar.gz"
        with tarfile.open(archive, "w:gz") as tf:
            for split, rows in (("train", train), ("val", validation)):
                payload = "".join(json.dumps(r) + "\n" for r in rows).encode()
                info = tarfile.TarInfo(f"data/testgen_r2_{split}.jsonl")
                info.size = len(payload)
                tf.addfile(info, io.BytesIO(payload))
        if audit_bundle(archive, "testgen"):
            raise ValueError("failed bundle audit")
        archive.replace(target)
    print("Dry run with reference substitutes" if args.dry_run else "Production", target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    for name in ("self-test", "generate-stock", "assemble"):
        mode.add_argument("--" + name, action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--base-url", default="http://127.0.0.1:8090/v1")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--early-stop", action="store_true", help="stop at Stock target plus 30 passes")
    args = parser.parse_args()
    if args.dry_run and not args.assemble:
        parser.error("--dry-run requires --assemble")
    if args.workers < 1 or (args.limit is not None and args.limit < 1):
        parser.error("workers and limit must be positive")
    groups = catalog()
    if args.self_test:
        verify([(t, answer(t)) for g in groups.values() for t in g], args.workers)
    elif args.generate_stock:
        generate(groups["stock"], args)
    else:
        assemble(groups, args)


if __name__ == "__main__":
    main()
