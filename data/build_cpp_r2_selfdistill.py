#!/usr/bin/env python3
"""Build the Cpp-R2 training archive. Run on an isolated disposable host:
Stock generation and assembly compile and execute model-produced C++.

--self-test --assemble --dry-run --out /tmp/test_cpp_r2.tar.gz uses reference
answers for the Stock quota. Production always requires a real --cache.
"""

import argparse
import hashlib
import io
import json
import random
import re
import sys
import tarfile
import tempfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data.cpp_r2_lib import hard, heldout, ownership, stock
from data.cpp_r2_lib.verify import verify
from scripts.audit_r2_bundle import (
    FORBIDDEN_SUBSTRINGS,
    audit_bundle,
    load_bundle,
    normalize_skeleton,
)

TARGET = ROOT / "dist/knurl_cpp_r2_bundle.tar.gz"
SYSTEM = (
    "Write a self-contained C++20 solution.hpp. Preserve the requested API. "
    "Pass Clang -Wall -Wextra -Wpedantic, ASan and UBSan. Avoid suppressions, "
    "system calls and main(). Return only the complete header in one cpp code block."
)


@dataclass(frozen=True)
class Task:
    family: str
    prompt: str
    header: str
    tests: str

    @property
    def key(self):
        content = json.dumps([SYSTEM, self.family, self.prompt, self.tests])
        return hashlib.sha256(content.encode()).hexdigest()

    def messages(self):
        return [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": self.prompt},
        ]

    def row(self, mode, answer=None):
        messages = self.messages()
        messages.append(
            {
                "role": "assistant",
                "content": answer or f"```cpp\n{self.header.strip()}\n```",
            }
        )
        return {
            "task_id": "cpp_r2_" + self.key,
            "family_id": self.family,
            "lang": "cpp",
            "mode": mode,
            "messages": messages,
        }


def eligible(row):
    blob = json.dumps(row, ensure_ascii=False).lower()
    return (
        not any(token in blob for token in FORBIDDEN_SUBSTRINGS)
        and sum(len(m["content"]) for m in row["messages"]) <= 12288
    )


def varied(items, family):
    groups = defaultdict(list)
    rng = random.Random(3509)
    for item in items:
        groups[family(item)].append(item)
    for group in groups.values():
        rng.shuffle(group)
    while groups:
        keys = list(groups)
        rng.shuffle(keys)
        for key in keys:
            yield groups[key].pop()
            if not groups[key]:
                del groups[key]


def catalog():
    pool = [Task(*t) for source in (stock, ownership) for t in source.tasks()]
    difficult = [Task(*t) for t in hard.tasks()]
    val = [Task(*t) for t in heldout.tasks()]
    all_tasks = pool + difficult + val
    families = {t.family for t in pool}
    reserved = {t.family for t in val}
    if (
        len(pool) < 680
        or len(families) < 40
        or len(difficult) != 192
        or len(val) != 128
        or len(reserved) != 10
        or reserved.intersection(t.family for t in pool + difficult)
        or len({" ".join(t.prompt.split()) for t in all_tasks}) != len(all_tasks)
        or any(
            not eligible(t.row("reference")) or "assert(" not in t.tests
            for t in all_tasks
        )
    ):
        raise ValueError("Invalid spec counts, families, prompts, tests or context")
    print(
        f"Stock pool {len(pool)} ({len(families)} families), hard {len(difficult)}, val {len(val)}",
        flush=True,
    )
    return list(varied(pool, lambda t: t.family)), difficult, val


def check_references(tasks, workers):
    errors = []
    with ThreadPoolExecutor(workers) as executor:
        for n, (task, error) in enumerate(
            zip(tasks, executor.map(lambda t: verify(t.header, t.tests), tasks)), 1
        ):
            if error:
                errors.append(task.key)
                print(task.family, task.prompt[:100], error, flush=True)
            if n % 100 == 0:
                print(f"Checked {n}/{len(tasks)}", flush=True)
    if errors:
        raise ValueError(f"{len(errors)} reference failures")
    print(f"Verified {len(tasks)}/{len(tasks)} references", flush=True)


def skeleton(row):
    return normalize_skeleton(row["messages"][-1]["content"], "cpp")


def replay():
    train, _ = load_bundle(ROOT / "dist/knurl_cpp_v1_bundle.tar.gz")
    rows, seen = [], set()
    shapes, families = Counter(), Counter()
    for row in varied(train, lambda r: r["family_id"]):
        family, shape = row["family_id"], skeleton(row)
        key = tuple(
            " ".join(m["content"].split())
            for m in row["messages"]
            if m["role"] != "system"
        )
        if (
            key in seen
            or not eligible(row)
            or shapes[shape] >= 11
            or families[family] >= 28
        ):
            continue
        rows.append(row)
        seen.add(key)
        shapes[shape] += 1
        families[family] += 1
        if len(rows) == 640:
            return rows
    raise ValueError(f"Only {len(rows)} eligible replay rows")


MODEL = "Qwen3.5-9B-Q8_0"


def is_stock(model):
    return re.search(r"(?i)(?:^|/)Qwen3\.5-9B[-_]Q8_0(?:\.gguf)?$", model) is not None


def read_cache(path):
    """Ignore a torn final append. Reject malformed completed records."""
    records = {}
    if path.exists():
        with path.open("rb") as stream:
            for line in stream:
                if not line.endswith(b"\n"):
                    break
                entry = json.loads(line)
                if (
                    is_stock(entry["model"])
                    and type(entry.get("attempts")) is int
                    and 1 <= entry["attempts"] <= 8
                ):
                    records[entry["key"]] = entry
    return records


def candidate_error(task, answer):
    match = re.fullmatch(r"```(?:cpp|c\+\+)\s*\n(.*?)\n```", answer, re.DOTALL)
    if not match or "```" in match[1] or not eligible(task.row("stock", answer)):
        return "Return only a concise complete solution.hpp in one cpp code block."
    return verify(match[1], task.tests)


def request_json(url, payload=None):
    from urllib.request import Request, urlopen

    request = Request(
        url,
        data=json.dumps(payload).encode() if payload else None,
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=300) as response:
        return json.load(response)


def sample(task, url, model):
    def chat(messages):
        data = request_json(
            url + "/chat/completions",
            {
                "model": model,
                "messages": messages,
                "temperature": 0.7,
                "top_p": 0.95,
                "max_tokens": 3072,
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )
        return (data["choices"][0]["message"]["content"] or "").strip()

    # Retain the first passing completion without rewriting its style.
    messages = task.messages()
    winner = None
    repaired = False
    for attempt in (1, 2):
        answer = chat(messages)
        error = candidate_error(task, answer)
        if not error:
            winner = answer
            break
        if attempt == 1:
            repair = chat(
                messages
                + [
                    {"role": "assistant", "content": answer},
                    {
                        "role": "user",
                        "content": f"{error}\nFix the solution and return the complete header.",
                    },
                ]
            )
            if not candidate_error(task, repair):
                winner, repaired = repair, True
                break
    return {
        "key": task.key,
        "family": task.family,
        "model": model,
        "attempts": attempt,
        "repaired": repaired,
        "answer": winner,
    }


def generate(pool, args):
    from concurrent.futures import as_completed

    records = read_cache(args.out)
    pending = [t for t in pool if t.key not in records][: args.limit]
    early_stop = getattr(args, "early_stop", False)
    remaining = 448 + 30 - sum(bool(records.get(t.key, {}).get("answer")) for t in pool)
    if early_stop and remaining <= 0:
        print("Stock quota plus margin already verified")
        return
    if not pending:
        print("No pending Stock tasks")
        return
    url = args.base_url.rstrip("/")
    try:
        listing = request_json(url + "/models")
    except OSError as exc:
        raise SystemExit(f"Cannot reach Stock at {url}: {exc}") from exc
    models = [m["id"] for m in listing["data"] if is_stock(m["id"])]
    if len(models) != 1:
        raise ValueError(
            f"Expected one Stock model. Serve the Q8_0 base with --alias {MODEL}"
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("a+b") as out, ThreadPoolExecutor(args.workers) as executor:
        # Discard only the incomplete line left by an interrupted writer.
        out.seek(0)
        for line in out:
            if not line.endswith(b"\n"):
                out.truncate(out.tell() - len(line))
        failures = 0
        while pending and (not early_stop or remaining > 0):
            # Preserve catalog order and never schedule more than the shortfall.
            size = remaining if early_stop else len(pending)
            batch, pending = pending[:size], pending[size:]
            futures = [executor.submit(sample, t, url, models[0]) for t in batch]
            for future in as_completed(futures):
                try:
                    entry = future.result()
                except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
                    print(f"Uncached generation error: {exc}", file=sys.stderr)
                    failures += 1
                    continue
                out.write((json.dumps(entry) + "\n").encode())
                out.flush()
                records[entry["key"]] = entry
                print(
                    entry["family"], "pass" if entry["answer"] else "exhausted", flush=True
                )
                remaining -= bool(entry["answer"])
    print(
        sum(bool(records.get(t.key, {}).get("answer")) for t in pool),
        "verified Stock answers",
    )
    if failures:
        raise RuntimeError(f"{failures} requests failed. Resume with the same cache.")


def verified_rows(pool, path, workers):
    records = read_cache(path)
    pairs = [(t, records[t.key]) for t in pool if records.get(t.key, {}).get("answer")]
    if len(pairs) < 160:
        raise ValueError(f"Need at least 160 matching Stock answers, found {len(pairs)}")
    rows = []
    with ThreadPoolExecutor(workers) as executor:
        for (task, entry), error in zip(
            pairs,
            executor.map(
                lambda pair: candidate_error(pair[0], pair[1]["answer"]), pairs
            ),
        ):
            if not error:
                row = task.row("stock", entry["answer"])
                row.update(source="stock", model=entry["model"], repaired=entry["repaired"])
                rows.append(row)
    # Spread the quota across distinct solution structures even if the model
    # repeatedly picks the same STL idiom for different prompt families.
    if len(rows) < 160:
        raise ValueError(f"Need at least 160 verified Stock rows, found {len(rows)}")
    chosen = list(varied(rows, skeleton))[:448]
    if len(chosen) < 448:
        failed = [t for t in pool if t.key in records and records[t.key]["answer"] is None]
        fill = failed[: 448 - len(chosen)]
        if len(chosen) + len(fill) < 448:
            raise ValueError("Need 448 eligible tasks. Resume --generate-stock.")
        check_references(fill, workers)
        source = "authored_cleanroom_fallback"
        chosen.extend(dict(t.row(source), source=source) for t in fill)
    return chosen


def assemble(path, chosen, difficult, val, dry_run):
    if len(chosen) != 448:
        raise ValueError(f"Need 448 eligible rows, have {len(chosen)}")
    train = replay() + chosen + [t.row("hard") for t in difficult]
    random.Random(3509).shuffle(train)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        archive = Path(tmp) / path.name
        with tarfile.open(archive, "w:gz") as tar:
            for split, rows in [
                ("train", train),
                ("val", [t.row("validation") for t in val]),
            ]:
                body = "".join(
                    json.dumps(r, ensure_ascii=False) + "\n" for r in rows
                ).encode()
                entry = tarfile.TarInfo(f"cpp_r2_{split}.jsonl")
                entry.size = len(body)
                tar.addfile(entry, io.BytesIO(body))
            if not dry_run:
                tar.add(
                    ROOT / "training/train_specialist_lora.py",
                    arcname="train_specialist_lora.py",
                )
        if audit_bundle(archive, "cpp"):
            raise ValueError("Audit rejected bundle")
        archive.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--generate-stock", action="store_true")
    parser.add_argument("--assemble", action="store_true")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Use reference substitutes in a temporary bundle",
    )
    parser.add_argument("--out", type=Path)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--early-stop", action="store_true", help="Stop at Stock quota plus 30 passes")
    parser.add_argument("--limit", type=int, help="Maximum number of new Stock tasks")
    parser.add_argument("--base-url", default="http://127.0.0.1:8090/v1")
    args = parser.parse_args()
    if args.workers < 1 or (args.limit is not None and args.limit < 1):
        parser.error("workers and limit must be positive")
    if args.generate_stock:
        if args.assemble or args.dry_run or not args.out or args.out.suffix != ".jsonl":
            parser.error("generate separately with --out CACHE.jsonl")
    elif not (args.self_test or args.assemble):
        parser.error("select --self-test, --generate-stock or --assemble")
    if args.dry_run and (
        not args.assemble
        or args.cache
        or not args.out
        or args.out.resolve().parent != Path("/tmp").resolve()
    ):
        parser.error("dry run requires --assemble --out /tmp/NAME.tar.gz and no cache")
    if args.assemble and args.out and not args.out.name.endswith(".tar.gz"):
        parser.error("assembly requires a .tar.gz output")
    if args.assemble and not args.dry_run and not args.cache:
        parser.error("production assembly requires --cache CACHE.jsonl")
    pool, difficult, val = catalog()
    if args.self_test or args.dry_run:
        check_references(pool + difficult + val, args.workers)
    if args.generate_stock:
        generate(pool, args)
    if args.assemble:
        if args.dry_run:
            print("DRY RUN: reference answers substituted for Stock")
            chosen = [t.row("dry_run_reference") for t in pool[:448]]
        else:
            chosen = verified_rows(pool, args.cache, args.workers)
            if not args.self_test:
                check_references(difficult + val, args.workers)
        assemble(args.out or TARGET, chosen, difficult, val, args.dry_run)


if __name__ == "__main__":
    main()
