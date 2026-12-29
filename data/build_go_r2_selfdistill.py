#!/usr/bin/env python3
"""Go R2 builder. Run generated code only in a disposable, isolated worker."""

from __future__ import annotations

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
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "data"))
from audit_r2_bundle import (
    FORBIDDEN_SUBSTRINGS,
    audit_bundle,
    load_bundle,
    normalize_skeleton,
)
from go_r2_lib.problems import format_references, problems

TARGET = ROOT / "dist/knurl_go_r2_bundle.tar.gz"
CACHE = ROOT / "data/go_r2_stock.jsonl"
MODEL = re.compile(r"qwen3[.]5[-_]9b[-_]q8_0(?:\.gguf)?$", re.IGNORECASE)
FENCE = re.compile(r"\s*```(?:go)?[ \t]*\n(.*?)\n```\s*", re.DOTALL)


def normalized(text):
    return re.sub(r"\s+", "", text).casefold()


def symbols(text):
    return set(re.findall(r"\bfunc\s+(?:\([^)]*\)\s*)?([A-Z]\w*)\s*[\[(]", text))


class Exclusions:
    def __init__(self):
        self.names, self.ids, self.code = set(), set(), set()
        for name in ("go", "go_exercism"):
            for line in (ROOT / f"data/eval_{name}_v1.jsonl").read_text().splitlines():
                row = json.loads(line)
                self.ids.add(row["task_id"])
                for field in ("broken_code", "reference_solution"):
                    self.names.update(symbols(row[field]))
                    self.code.add(normalized(row[field]))
                self.code.add(normalized(row["description"]))
        self.code.discard("")

    def clean(self, key, messages):
        body = "\n".join(m["content"] for m in messages)
        compact = normalized(body)
        return (
            key not in self.ids
            and len(body) - len(messages) + 1 <= 12288
            and not any(s in compact for s in FORBIDDEN_SUBSTRINGS)
            and not any(s in compact for s in self.code)
            and not symbols(body) & self.names
        )


def replay(exclusions):
    rows, _ = load_bundle(ROOT / "dist/knurl_go_v2_1_bundle.tar.gz")
    random.Random(24).shuffle(rows)
    seen, families, shapes = set(), Counter(), Counter()
    result = []
    for r in rows:
        messages = r["messages"]
        prompt = normalized(messages[1]["content"])
        answer = normalized(messages[-1]["content"])
        family = r["family_id"]
        shape = normalize_skeleton(messages[-1]["content"], "go")
        if (
            prompt in seen
            or answer in seen
            or families[family] >= 28
            or shapes[shape] >= 11
            or not exclusions.clean(r["task_id"], messages)
        ):
            continue
        seen.update((prompt, answer))
        families[family] += 1
        shapes[shape] += 1
        result.append(dict(r, provenance="replay"))
        if len(result) == 640:
            print(
                f"Replay {len(result)}, families {len(families)}, max family {max(families.values())}, max skeleton {max(shapes.values())}"
            )
            return result
    raise ValueError(f"Only {len(result)} eligible replay rows")


def write_package(folder, task, code):
    folder.mkdir(exist_ok=True)
    (folder / "solution.go").write_text(code)
    (folder / "policy_test.go").write_text(task.tests)
    if task.support:
        (folder / "api.go").write_text(task.support)


def go_test(folder, workers=1):
    env = dict(
        os.environ,
        GOPROXY="off",
        GOWORK="off",
        GOTOOLCHAIN="local",
        GORACE="atexit_sleep_ms=0 halt_on_error=1",
        GOFLAGS="",
    )
    (folder / "go.mod").write_text("module example.org/telemetry\n\ngo 1.24\n")
    try:
        result = subprocess.run(
            [
                "go",
                "test",
                "-race",
                "-count=1",
                "-timeout=5s",
                "-p",
                str(workers),
                "./...",
            ],
            cwd=folder,
            check=False,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=180 if workers > 1 else 90,
        )
    except subprocess.TimeoutExpired:
        return "go test timed out"
    if result.returncode:
        return result.stdout.decode(errors="replace")[:3000] or "go test failed"
    return ""


def verify(entries, workers):
    for start in range(0, len(entries), 48):
        with tempfile.TemporaryDirectory() as tmp:
            for task, code in entries[start : start + 48]:
                write_package(Path(tmp) / task.key, task, code)
            error = go_test(Path(tmp), workers)
            if error:
                raise RuntimeError(error)
    print(f"go test -race passed {len(entries)}/{len(entries)}")


def request(url, payload=None):
    data = json.dumps(payload).encode() if payload else None
    req = urllib.request.Request(url, data, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.load(r)


def fingerprint(task):
    return hashlib.sha256(
        repr((task.messages(), task.tests, task.support)).encode()
    ).hexdigest()


def candidate(task, answer, exclusions):
    match = FENCE.fullmatch(answer)
    if not match or "```" in match[1]:
        return None
    if not exclusions.clean(
        task.key, task.messages() + [{"role": "assistant", "content": answer}]
    ):
        return None
    return match[1]


def sample(task, url, model, exclusions, previous):
    messages = task.messages()

    def draw():
        response = request(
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
        return response["choices"][0]["message"]["content"]

    def test(answer):
        code = candidate(task, answer, exclusions)
        if not code:
            return "Return one complete Go code block only."
        with tempfile.TemporaryDirectory() as tmp:
            write_package(Path(tmp), task, code)
            return go_test(Path(tmp))

    if any(r["passed"] for r in previous):
        return
    for n in range(len(previous), 2):
        answer = draw()
        error = test(answer)
        repaired = bool(error) and n == 0
        if repaired:
            messages.extend(
                [
                    {"role": "assistant", "content": answer},
                    {
                        "role": "user",
                        "content": "Fix the solution and return the complete file.\n"
                        + error,
                    },
                ]
            )
            answer = draw()
            del messages[2:]
            error = test(answer)
        yield {
            "task_id": task.key,
            "spec": fingerprint(task),
            "model": model,
            "attempt": n,
            "repaired": repaired,
            "passed": not error,
            "answer": answer,
        }
        if not error:
            break


def read_cache(path, tasks):
    records = {p.key: [] for p in tasks if p.group == "stock"}
    specs = {p.key: fingerprint(p) for p in tasks}
    if path.exists():
        with path.open() as f:
            for line in f:
                if not line.endswith("\n"):
                    break
                row = json.loads(line)
                key = row["task_id"]
                if (
                    key not in records
                    or row["spec"] != specs[key]
                    or not MODEL.fullmatch(row["model"])
                    # Legacy attempts are zero-based, one line per candidate.
                    or type(row["attempt"]) is not int
                    or type(row["passed"]) is not bool
                    or row["attempt"] != len(records[key])
                    or row["attempt"] >= 8
                ):
                    raise ValueError(f"Incompatible cache at {key}")
                records[key].append(row)
    return records


def generate(args, tasks, exclusions):
    url = args.base_url.rstrip("/")
    models = [
        m["id"] for m in request(url + "/models")["data"] if MODEL.fullmatch(m["id"])
    ]
    if len(models) != 1:
        raise ValueError("Serve Stock with --alias Qwen3.5-9B-Q8_0 --reasoning off")
    path = args.out or CACHE
    records = read_cache(path, tasks)
    pending = [
        p
        for p in tasks
        if p.group == "stock"
        and len(records[p.key]) < 2
        and not any(r["passed"] for r in records[p.key])
    ]
    pending.sort(key=lambda p: p.index)  # one variant per family per round
    pending = pending[: args.limit]
    passed = sum(any(r["passed"] for r in rows) for rows in records.values())
    path.parent.mkdir(parents=True, exist_ok=True)
    # One writer. Discard only a torn final record after an interrupted append.
    with path.open("a+b") as f, ThreadPoolExecutor(args.workers) as pool:
        f.seek(0)
        for line in f:
            if not line.endswith(b"\n"):
                f.truncate(f.tell() - len(line))

        def run(p):
            return list(sample(p, url, models[0], exclusions, records[p.key]))

        while pending:
            budget = 750 - passed if getattr(args, "early_stop", False) else len(pending)
            if budget <= 0:
                break
            futures = [pool.submit(run, p) for p in pending[:budget]]
            pending = pending[budget:]
            for future in as_completed(futures):
                rows = future.result()
                for row in rows:
                    f.write((json.dumps(row) + "\n").encode())
                f.flush()
                passed += any(r["passed"] for r in rows)
                print(rows[0]["task_id"], "finished", flush=True)


def row_for(task, answer, provenance):
    return {
        "task_id": task.key,
        "family_id": task.family,
        "provenance": provenance,
        "messages": task.messages() + [{"role": "assistant", "content": answer}],
    }


def assemble(args, tasks, refs, exclusions):
    out = args.out or TARGET
    if args.dry_run and out.resolve() == TARGET.resolve():
        raise ValueError("Use a separate --out for dry runs")
    records = {} if args.dry_run else read_cache(args.cache, tasks)
    train = replay(exclusions)
    val, checks = [], []
    counts = Counter()
    shapes = Counter(
        normalize_skeleton(r["messages"][-1]["content"], "go") for r in train
    )
    for p in tasks:
        if p.group == "stock":
            continue
        answer = "```go\n" + refs[p.key].rstrip() + "\n```"
        row = row_for(p, answer, p.group)
        if p.group == "hard":
            train.append(row)
            shapes[normalize_skeleton(answer, "go")] += 1
        else:
            val.append(row)
        checks.append((p, refs[p.key]))
    # Sample policies across the full grid, keeping families interleaved.
    stock = [p for p in tasks if p.group == "stock"]
    order = list(range(24))
    random.Random(24).shuffle(order)
    stock.sort(key=lambda p: order[p.index])
    failed = []
    verified = 0
    for p in stock:
        if len(train) == 1600:
            continue
        if args.dry_run:
            options = [{"answer": "```go\n" + refs[p.key].rstrip() + "\n```"}]
        else:
            options = [r for r in records[p.key] if r["passed"]]
            if records[p.key] and not options:
                failed.append(p)
        for record in options:
            answer = record["answer"]
            code = candidate(p, answer, exclusions)
            shape = normalize_skeleton(answer, "go")
            if code is None or shapes[shape] >= 18:
                continue
            row = row_for(p, answer, "dry_reference" if args.dry_run else "stock")
            if not args.dry_run:
                verified += 1
                row.update({k: record[k] for k in ("model", "attempt", "repaired")})
            train.append(row)
            checks.append((p, code))
            shapes[shape] += 1
            break
    if not args.dry_run and verified < 250:
        raise ValueError(f"need at least 250 verified Stock tasks, have {verified}")
    for p in failed:
        if len(train) == 1600:
            break
        answer = "```go\n" + refs[p.key].rstrip() + "\n```"
        shape = normalize_skeleton(answer, "go")
        if shapes[shape] >= 18 or not exclusions.clean(
            p.key, p.messages() + [{"role": "assistant", "content": answer}]
        ):
            continue
        source = "authored_cleanroom_fallback"
        train.append(dict(row_for(p, answer, source), source=source))
        checks.append((p, refs[p.key]))
        shapes[shape] += 1
    for r in train + val:
        counts[r["provenance"]] += 1
        if not exclusions.clean(r["task_id"], r["messages"]):
            raise ValueError("Excluded: " + r["task_id"])
    print(dict(counts))
    if len(train) != 1600 or len(val) != 160 or counts["hard"] != 240:
        raise ValueError("Incomplete split. Generate more passing Stock tasks.")
    if not args.dry_run:
        verify(checks, args.workers)
    random.Random(24).shuffle(train)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        archive = Path(tmp) / "bundle.tar.gz"
        with tarfile.open(archive, "w:gz") as tf:
            for split, rows in (("train", train), ("val", val)):
                data = "".join(json.dumps(r) + "\n" for r in rows).encode()
                info = tarfile.TarInfo(f"go_r2_{split}.jsonl")
                info.size = len(data)
                tf.addfile(info, io.BytesIO(data))
        if audit_bundle(archive, "go"):
            raise ValueError("Bundle rejected")
        archive.replace(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    for name in ("self-test", "generate-stock", "assemble"):
        mode.add_argument("--" + name, action="store_true")
    parser.add_argument(
        "--dry-run", action="store_true", help="assemble reference placeholders only"
    )
    parser.add_argument("--base-url", default="http://127.0.0.1:8090/v1")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--early-stop", action="store_true", help="stop at Stock target plus 30 passes")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--cache", type=Path, default=CACHE)
    args = parser.parse_args()
    if args.workers < 1 or (args.dry_run and not args.assemble):
        parser.error("Use positive workers and --dry-run only with --assemble")
    tasks = list(problems())
    exclusions = Exclusions()
    if len({p.prompt for p in tasks}) != 1360 or len({p.key for p in tasks}) != 1360:
        raise ValueError("Duplicate or missing specs")
    for p in tasks:
        if not exclusions.clean(p.key, p.messages() + [{"content": p.answer}]):
            raise ValueError("Excluded reference: " + p.key)
    print(Counter(p.group for p in tasks), len({p.family for p in tasks}), "families")
    if not args.dry_run and not shutil.which("go"):
        parser.error("Go 1.24+ with CGO is required for go test -race")
    if args.generate_stock:
        # Reject a broken compiler/race environment before recording model failures.
        verify([(tasks[0], tasks[0].answer)], args.workers)
        generate(args, tasks, exclusions)
    else:
        refs = (
            {p.key: p.answer for p in tasks}
            if args.dry_run
            else format_references(tasks)
        )
        if args.self_test:
            verify([(p, refs[p.key]) for p in tasks], args.workers)
        else:
            assemble(args, tasks, refs, exclusions)


if __name__ == "__main__":
    main()
