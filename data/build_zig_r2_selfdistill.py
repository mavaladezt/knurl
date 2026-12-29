#!/usr/bin/env python3
"""Build Zig R2 on an isolated worker. zig test runs generated native code."""

import argparse
import hashlib
import io
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data.zig_r2_lib.specs import catalog
from scripts import audit_r2_bundle as audit

TARGET = ROOT / "dist/knurl_zig_r2_bundle.tar.gz"
REPLAY = ROOT / "dist/knurl_zig_v1_bundle.tar.gz"
CACHE = ROOT / "data/zig_r2_stock.jsonl"


def clean(messages):
    blob = json.dumps(messages).lower()
    return sum(len(m["content"]) for m in messages) <= 12288 and not any(
        word in blob for word in audit.FORBIDDEN_SUBSTRINGS
    )


def skeleton(row):
    return audit.normalize_skeleton(row["messages"][-1]["content"], "zig")


def replay():
    buckets = defaultdict(list)
    seen = set()
    for row in audit.load_bundle(REPLAY)[0]:
        messages = row["messages"]
        key = tuple(
            " ".join(m["content"].split()) for m in messages if m["role"] != "system"
        )
        if key in seen or not clean(messages):
            continue
        seen.add(key)
        buckets[skeleton(row)].append(
            dict(row, source="replay", family=row["family_id"])
        )
    result = []
    counts = Counter()
    # The audit denominator is all 960 train rows. Round-robin across 46 skeletons.
    for _ in range(17):
        for bucket in buckets.values():
            while bucket:
                row = bucket.pop()
                family = row["family"]
                if counts[family] < 17:
                    result.append(row)
                    counts[family] += 1
                    break
            if len(result) == 384:
                return result
    raise ValueError("Insufficient clean replay diversity")


def require_zig():
    if (
        not shutil.which("zig")
        or subprocess.check_output(["zig", "version"], text=True).strip() != "0.14.0"
    ):
        raise SystemExit("Zig 0.14.0 required on PATH")


def verify(task, code, format_reference=False):
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "solution.zig"
        src.write_text(code)
        (Path(tmp) / "eval_tests.zig").write_text(task.tests)
        steps = [
            (["test", "--test-no-exec", "eval_tests.zig"], 90),
            (["test", "eval_tests.zig"], 60),
            (["fmt", "--check", "solution.zig"], 10),
        ]
        if format_reference:
            steps.insert(0, (["fmt", "solution.zig"], 10))
        env = os.environ.copy()
        env["ZIG_LOCAL_CACHE_DIR"] = str(Path(tmp) / ".zig-cache")
        env["ZIG_GLOBAL_CACHE_DIR"] = str(Path(tmp) / ".zig-global")
        for flags, timeout in steps:
            try:
                proc = subprocess.run(
                    ["zig", *flags],
                    check=False,
                    cwd=tmp,
                    env=env,
                    capture_output=True,
                    timeout=timeout,
                )
            except subprocess.TimeoutExpired:
                return None, "zig " + flags[0] + " timed out"
            if proc.returncode:
                return None, "zig " + " ".join(flags) + " failed\n" + (
                    proc.stderr + proc.stdout
                ).decode(errors="replace")[:2000]
        return src.read_text(), ""


def reference(task):
    code, err = verify(task, task.code, True)
    if err:
        raise ValueError(f"{task.key}: {err}")
    return code


def is_stock(model):
    name = re.sub("[^a-z0-9]", "", model.lower())
    return (
        "qwen359b" in name
        and "q80" in name
        and "lora" not in name
        and "knurl" not in name
    )


def request(url, payload=None):
    req = Request(
        url,
        data=json.dumps(payload).encode() if payload else None,
        headers={"Content-Type": "application/json"},
    )
    with urlopen(req, timeout=300) as response:
        return json.load(response)


def fingerprint(task):
    return hashlib.sha256(
        (json.dumps(task.messages()) + task.tests).encode()
    ).hexdigest()


def fenced(code):
    return "```zig\n" + code.rstrip() + "\n```"


def sample(task, url, model):
    initial = task.messages()

    def completion(messages):
        result = request(
            url + "/chat/completions",
            {
                "model": model,
                "messages": messages,
                "temperature": 0.7,
                "top_p": 0.95,
                "max_tokens": 4096,
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )
        return result["choices"][0]["message"]["content"] or ""

    def check(answer):
        match = re.fullmatch(r"\s*```zig\s*\n(.*?)```\s*", answer, re.DOTALL)
        if not match or not clean(initial + [{"role": "assistant", "content": answer}]):
            return None, "Return one complete Zig code block."
        return verify(task, match[1])

    record = {
        "task_id": task.key,
        "model": model,
        "fingerprint": fingerprint(task),
        "zig": "0.14.0",
    }
    for n in (1, 2):
        answer = completion(initial)
        code, err = check(answer)
        if code:
            return dict(record, code=code, samples=n, repaired=False)
        if n == 1:
            repair = completion(
                initial
                + [
                    {"role": "assistant", "content": answer},
                    {
                        "role": "user",
                        "content": err
                        + "\nFix the failure. Return the entire formatted file in one zig block.",
                    },
                ]
            )
            code, _ = check(repair)
            if code:
                return dict(record, code=code, samples=n, repaired=True)
    return dict(record, code=None, samples=2, repaired=False)


def cached(path, tasks):
    records = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            t = tasks.get(r["task_id"])
            if (
                t
                and r["fingerprint"] == fingerprint(t)
                and is_stock(r["model"])
                and r["zig"] == "0.14.0"
                and type(r.get("samples")) is int
                and 1 <= r["samples"] <= 8
            ):
                records[t.key] = r
    return records


def generate(args, tasks):
    path = args.out or args.cache
    # Recover interrupted final writes without discarding complete earlier records.
    if path.exists() and path.stat().st_size:
        with path.open("rb+") as cache:
            data = cache.read()
            if not data.endswith(b"\n"):
                tail = data.rsplit(b"\n", 1)[-1]
                try:
                    json.loads(tail)
                except (json.JSONDecodeError, UnicodeDecodeError):
                    cache.truncate(len(data) - len(tail))
                else:
                    cache.write(b"\n")
    records = cached(path, {t.key: t for t in tasks})
    pending = [t for t in tasks if t.key not in records][: args.limit]
    early_stop = getattr(args, "early_stop", False)
    remaining = 432 + 30 - sum(bool(r["code"]) for r in records.values())
    if early_stop and remaining <= 0:
        print("Stock quota plus margin already verified")
        return
    url = args.base_url.rstrip("/")
    model = next(
        (m["id"] for m in request(url + "/models")["data"] if is_stock(m["id"])), None
    )
    if not model:
        raise SystemExit("Expected a Stock Qwen3.5-9B Q8_0 model ID from /models")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f, ThreadPoolExecutor(args.workers) as pool:
        while pending and (not early_stop or remaining > 0):
            # Preserve catalog order and never schedule more than the shortfall.
            size = remaining if early_stop else len(pending)
            batch, pending = pending[:size], pending[size:]
            jobs = [pool.submit(sample, t, url, model) for t in batch]
            for future in as_completed(jobs):
                try:
                    record = future.result()
                except Exception:
                    for job in jobs:
                        job.cancel()
                    raise
                print(json.dumps(record), file=f, flush=True)
                records[record["task_id"]] = record
                print(
                    record["task_id"], "pass" if record["code"] else "exhausted", flush=True
                )
                remaining -= bool(record["code"])
    print("Verified Stock tasks:", sum(bool(r["code"]) for r in records.values()))


def row(t, code, source):
    return {
        "task_id": t.key,
        "root_task_id": t.key,
        "family": t.family,
        "family_id": t.family,
        "lang": "zig",
        "kind": "single_turn",
        "source": source,
        "messages": t.messages() + [{"role": "assistant", "content": fenced(code)}],
    }


def assemble(args, stock, hard, val):
    dest = args.out or TARGET
    if args.dry_run and (dest.resolve() == TARGET.resolve() or not args.out):
        raise SystemExit("Specify a separate --out for the reference-only dry run")
    records = {} if args.dry_run else cached(args.cache, {t.key: t for t in stock})
    if not args.dry_run and sum(bool(r["code"]) for r in records.values()) < 220:
        raise ValueError(
            "Need at least 220 verified Stock tasks. Resume --generate-stock first."
        )
    train = replay()
    with ThreadPoolExecutor(args.workers) as pool:
        refs = (
            [t.code for t in hard + val]
            if args.dry_run
            else pool.map(reference, hard + val)
        )
        rows = [
            row(t, code, "hard" if t in hard else "validation")
            for t, code in zip(hard + val, refs)
        ]
        train.extend(rows[: len(hard)])
        validation = rows[len(hard) :]
        counts = Counter(map(skeleton, train))
        for t in stock:
            record = records.get(t.key, {})
            code = t.code if args.dry_run else record.get("code")
            if not code:
                continue
            r = row(t, code, "dry_run_reference" if args.dry_run else "stock")
            skel = skeleton(r)
            if not clean(r["messages"]) or counts[skel] >= 11:
                continue
            if record:
                r.update(
                    model=record["model"],
                    repaired=record["repaired"],
                    samples=record["samples"],
                )
            train.append(r)
            counts[skel] += 1
            if len(train) == 960:
                break
        if not args.dry_run:
            if len(train) - 528 < 220:
                raise ValueError("Need at least 220 eligible Stock rows")
            by_key = {t.key: t for t in stock}

            def recheck(r):
                key = r["task_id"]
                _, err = verify(by_key[key], records[key]["code"])
                if err:
                    raise ValueError(f"{key}: {err}")

            list(pool.map(recheck, train[528:]))
            failed = [t for t in stock if t.key in records and records[t.key]["code"] is None]
            while len(train) < 960 and failed:
                batch = failed[: 960 - len(train)]
                failed = failed[len(batch) :]
                for t, code in zip(batch, pool.map(reference, batch)):
                    r = row(t, code, "authored_cleanroom_fallback")
                    skel = skeleton(r)
                    if clean(r["messages"]) and counts[skel] < 11:
                        train.append(r)
                        counts[skel] += 1
        if len(train) != 960:
            raise ValueError(f"Only {len(train) - 528}/432 eligible rows. Resume --generate-stock.")
    if (
        max(counts.values()) > 17
        or max(Counter(r["family"] for r in train).values()) > 43
    ):
        raise ValueError("Training concentration exceeded")
    random.Random(234).shuffle(train)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        pending = Path(tmp) / dest.name
        with tarfile.open(pending, "w:gz") as tf:
            for split, items in [("train", train), ("val", validation)]:
                data = "".join(json.dumps(r) + "\n" for r in items).encode()
                info = tarfile.TarInfo(f"zig_r2_{split}.jsonl")
                info.size = len(data)
                tf.addfile(info, io.BytesIO(data))
        if audit.audit_bundle(pending, "zig"):
            raise ValueError("Audit failed")
        pending.replace(dest)
    print(Counter(r["source"] for r in train + validation))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    for flag in ("self-test", "generate-stock", "assemble"):
        mode.add_argument("--" + flag, action="store_true")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Assemble with unverified reference placeholders only",
    )
    parser.add_argument("--base-url", default="http://127.0.0.1:8090/v1")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--early-stop", action="store_true", help="Stop at Stock quota plus 30 passes")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--cache", type=Path, default=CACHE)
    args = parser.parse_args()
    if args.workers < 1 or (args.limit is not None and args.limit < 0):
        parser.error("Use positive workers and nonnegative limit")
    if args.dry_run and not args.assemble:
        parser.error("--dry-run requires --assemble")
    stock, hard, val = catalog()
    print(f"Catalog: {len(stock)} stock, {len(hard)} hard, {len(val)} validation")
    if args.self_test:
        if not shutil.which("zig"):
            print("SKIP zig test: Zig 0.14.0 unavailable")
            return
        require_zig()
        with ThreadPoolExecutor(args.workers) as pool:
            print(
                "Verified references:",
                len(list(pool.map(reference, stock + hard + val))),
            )
    elif args.generate_stock:
        require_zig()
        generate(args, stock)
    else:
        if not args.dry_run:
            require_zig()
        assemble(args, stock, hard, val)


if __name__ == "__main__":
    main()
