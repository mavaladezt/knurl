"""LiveCodeBench v6 (Jan-Apr 2025, 175 Python problems) external evaluator with deterministic dev/sealed split."""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import pickle
import re
import statistics
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

import httpx

PY_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def decode_tests(row: dict) -> list[dict]:
    pub = json.loads(row["public_test_cases"])
    raw_priv = row.get("private_test_cases", "")
    priv = []
    if raw_priv:
        try:
            priv = json.loads(raw_priv)
        except Exception:
            priv = json.loads(pickle.loads(zlib_decompress(base64.b64decode(raw_priv))))
    return list(pub) + list(priv)


def zlib_decompress(data: bytes) -> bytes:
    import zlib
    return zlib.decompress(data)


def make_split_manifest(rows: list[dict], manifest_path: Path) -> dict[str, str]:
    if manifest_path.exists():
        return json.loads(manifest_path.read_text(encoding="utf-8"))["splits"]
    buckets: dict[str, list[str]] = defaultdict(list)
    for r in rows:
        buckets[r.get("difficulty", "unknown")].append(str(r["question_id"]))
    splits: dict[str, str] = {}
    for diff in sorted(buckets):
        qids = sorted(
            buckets[diff],
            key=lambda q: hashlib.sha256(f"lcb_v6:{q}".encode()).hexdigest(),
        )
        half = len(qids) // 2
        for i, qid in enumerate(qids):
            splits[qid] = "dev" if i < half else "sealed"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(
            {
                "created_utc": datetime.now(UTC).isoformat(),
                "total": len(rows),
                "dev_count": sum(1 for v in splits.values() if v == "dev"),
                "sealed_count": sum(1 for v in splits.values() if v == "sealed"),
                "splits": splits,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return splits


def extract_code(text: str) -> str:
    m = PY_FENCE_RE.findall(text or "")
    return m[-1].strip() if m else ""


def norm_out(s: str) -> str:
    return "\n".join(line.rstrip() for line in s.strip().splitlines())


def verify_stdin(code: str, tests: list[dict], timeout_s: float = 4.0) -> tuple[bool, int, int, str]:
    if not code.strip():
        return False, 0, len(tests), "empty_code"
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "sol.py"
        p.write_text(code + "\n", encoding="utf-8")
        passed = 0
        for idx, tc in enumerate(tests):
            try:
                res = subprocess.run(
                    [sys.executable, str(p)],
                    input=tc["input"],
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                    cwd=td,
                )
            except subprocess.TimeoutExpired:
                return False, passed, len(tests), f"timeout_on_case_{idx}"
            if res.returncode != 0:
                return False, passed, len(tests), f"runtime_err_case_{idx}: {(res.stderr or '')[-160:]}"
            if norm_out(res.stdout) != norm_out(tc["output"]):
                return False, passed, len(tests), f"wrong_answer_case_{idx}"
            passed += 1
        return True, passed, len(tests), ""


def verify_functional(code: str, func_name: str, tests: list[dict], timeout_s: float = 15.0) -> tuple[bool, int, int, str]:
    if not code.strip():
        return False, 0, len(tests), "empty_code"
    harness = f"""
import json, sys
from typing import *
from collections import *
from functools import *
from itertools import *
from heapq import *
from bisect import *
from math import *

{code}

tests = json.loads(open("tests.json", encoding="utf-8").read())
sol = Solution() if "Solution" in globals() else None
fn = getattr(sol, {func_name!r}, None) if sol is not None else globals().get({func_name!r})
if fn is None:
    print("ERR:missing_func")
    sys.exit(2)
passed = 0
for idx, tc in enumerate(tests):
    args = [json.loads(line) for line in tc["input"].splitlines() if line.strip() != ""]
    expected = json.loads(tc["output"])
    got = fn(*args)
    if got != expected:
        print(f"WA:{{idx}}:{{passed}}")
        sys.exit(1)
    passed += 1
print(f"OK:{{passed}}")
"""
    with tempfile.TemporaryDirectory() as td:
        (Path(td) / "tests.json").write_text(json.dumps(tests), encoding="utf-8")
        runner = Path(td) / "run.py"
        runner.write_text(harness, encoding="utf-8")
        try:
            res = subprocess.run(
                [sys.executable, str(runner)],
                capture_output=True,
                text=True,
                timeout=timeout_s,
                cwd=td,
            )
        except subprocess.TimeoutExpired:
            return False, 0, len(tests), "timeout"
        out = (res.stdout or "").strip()
        if res.returncode == 0 and out.startswith("OK:"):
            n = int(out.split(":")[1])
            return True, n, len(tests), ""
        return False, 0, len(tests), (out or res.stderr or "err")[-200:]


def build_messages(row: dict) -> list[dict[str, str]]:
    starter = (row.get("starter_code") or "").strip()
    if starter:
        user = (
            f"### Problem: {row['question_title']}\n\n{row['question_content'].strip()}\n\n"
            f"### Starter Code\n```python\n{starter}\n```\n\n"
            "Implement the solution cleanly in Python 3, preserving the exact class and method signature. "
            "Return only the complete Python code inside one ```python code block."
        )
    else:
        user = (
            f"### Problem: {row['question_title']}\n\n{row['question_content'].strip()}\n\n"
            "Write a complete standalone Python 3 program that reads from standard input and writes to standard output. "
            "Return only the complete Python code inside one ```python code block."
        )
    return [
        {
            "role": "system",
            "content": "You are an expert competitive programmer in Python 3. Return only clean, fast Python 3 code inside one ```python code block.",
        },
        {"role": "user", "content": user},
    ]


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate model on LiveCodeBench v6.")
    ap.add_argument("--jsonl", type=Path, required=True)
    ap.add_argument("--split", choices=["dev", "sealed", "all"], default="dev")
    ap.add_argument("--base-url", type=str, required=True)
    ap.add_argument("--model", type=str, required=True)
    ap.add_argument("--tag", type=str, required=True)
    ap.add_argument("--results-dir", type=Path, required=True)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--reasoning-budget", type=int, default=None)
    ap.add_argument("--timeout", type=float, default=120.0)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--api-key", type=str, default=os.environ.get("OPENROUTER_API_KEY") or os.environ.get("OPENAI_API_KEY") or "")
    args = ap.parse_args()

    all_rows = [json.loads(x) for x in args.jsonl.read_text(encoding="utf-8").splitlines() if x.strip()]
    splits = make_split_manifest(all_rows, args.jsonl.parent / "v6_split_manifest.json")
    rows = [r for r in all_rows if args.split == "all" or splits[str(r["question_id"])] == args.split]
    if args.limit:
        rows = rows[: args.limit]

    args.results_dir.mkdir(parents=True, exist_ok=True)
    print(f"[lcb-v6] tag={args.tag} split={args.split} tasks={len(rows)}", flush=True)

    records, latencies, speeds = [], [], []
    by_diff: dict[str, list[bool]] = defaultdict(list)
    infra_errors = 0

    headers = {"Authorization": f"Bearer {args.api_key}"} if args.api_key else {}
    with httpx.Client(timeout=args.timeout, headers=headers) as client:
        for idx, row in enumerate(rows, 1):
            msgs = build_messages(row)
            t0 = time.perf_counter()
            raw, tps, err = "", 0.0, ""
            eff_max = args.max_tokens + (args.reasoning_budget if args.reasoning_budget and args.reasoning_budget > 0 else 0)
            req_payload: dict[str, object] = {
                "model": args.model,
                "messages": msgs,
                "temperature": 0.0,
                "seed": 42,
                "max_tokens": eff_max,
            }
            if args.reasoning_budget is not None:
                req_payload["reasoning_budget_tokens"] = int(args.reasoning_budget)
                req_payload["chat_template_kwargs"] = {"enable_thinking": int(args.reasoning_budget) > 0}
            for _attempt in range(3):
                try:
                    resp = client.post(
                        f"{args.base_url.rstrip('/')}/chat/completions",
                        json=req_payload,
                    )
                    resp.raise_for_status()
                    body = resp.json()
                    raw = body["choices"][0]["message"]["content"] or ""
                    tps = float(body.get("timings", {}).get("predicted_per_second", 0.0) or 0.0)
                    err = ""
                    break
                except Exception as exc:
                    err = str(exc)[:200]
                    if _attempt < 2:
                        time.sleep(2.5 * (_attempt + 1))
            if err:
                infra_errors += 1
            dt = time.perf_counter() - t0
            latencies.append(dt)
            if tps > 0:
                speeds.append(tps)

            code = extract_code(raw)
            fmt_ok = bool(code)
            tests = decode_tests(row)
            ttype = tests[0]["testtype"] if tests else "stdin"
            if not fmt_ok:
                passed, n_ok, n_tot, verr = False, 0, len(tests), "no_code_block"
            elif ttype == "functional":
                meta = json.loads(row.get("metadata") or "{}")
                passed, n_ok, n_tot, verr = verify_functional(code, meta.get("func_name", ""), tests)
            else:
                passed, n_ok, n_tot, verr = verify_stdin(code, tests)

            diff = row.get("difficulty", "unknown")
            by_diff[diff].append(passed)
            records.append(
                {
                    "question_id": str(row["question_id"]),
                    "difficulty": diff,
                    "testtype": ttype,
                    "format_valid": fmt_ok,
                    "passed": passed,
                    "cases_passed": n_ok,
                    "cases_total": n_tot,
                    "verify_error": verr,
                    "infra_error": err,
                    "latency_s": round(dt, 3),
                    "tok_s": round(tps, 2),
                }
            )
            if idx % 15 == 0 or idx == len(rows):
                pr = sum(r["passed"] for r in records) / len(records)
                print(
                    f"  [{idx:3d}/{len(rows)}] pass@1={pr*100:5.1f}% p50={statistics.median(latencies):.2f}s "
                    f"tok/s={statistics.median(speeds) if speeds else 0:.1f}",
                    flush=True,
                )

    summary = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "tag": args.tag,
        "model": args.model,
        "split": args.split,
        "num_tasks": len(records),
        "pass@1": round(sum(r["passed"] for r in records) / len(records), 4),
        "format_valid_rate": round(sum(r["format_valid"] for r in records) / len(records), 4),
        "infra_errors": infra_errors,
        "p50_latency_s": round(statistics.median(latencies), 3),
        "median_tok_s": round(statistics.median(speeds), 2) if speeds else 0.0,
        "by_difficulty": {
            k: {"count": len(v), "pass@1": round(sum(v) / len(v), 4)}
            for k, v in sorted(by_diff.items())
        },
        "records": records,
    }
    ts = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    out_p = args.results_dir / f"{args.tag}_{args.split}_{ts}.json"
    out_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "records"}, indent=2), flush=True)
    print(f"Saved: {out_p}", flush=True)


if __name__ == "__main__":
    main()
