"""CanItEdit (nuprl/CanItEdit, 105 tasks) external benchmark evaluator with deterministic dev/sealed split."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pyarrow.parquet as pq

PY_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
DIFF_FENCE_RE = re.compile(r"```(?:diff|patch)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def make_split_manifest(rows: list[dict], manifest_path: Path) -> dict[str, str]:
    if manifest_path.exists():
        return json.loads(manifest_path.read_text(encoding="utf-8"))["splits"]
    ordered = sorted(
        [str(r["id"]) for r in rows],
        key=lambda x: hashlib.sha256(f"canitedit_v1:{x}".encode()).hexdigest(),
    )
    half = len(ordered) // 2
    splits = {rid: ("dev" if i < half else "sealed") for i, rid in enumerate(ordered)}
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(
            {
                "created_utc": datetime.now(UTC).isoformat(),
                "total": len(ordered),
                "dev_count": half,
                "sealed_count": len(ordered) - half,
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
    return m[-1] if m else ""


def run_python_tests(code: str, tests: str, timeout_s: float = 15.0) -> tuple[bool, str]:
    if not code.strip():
        return False, "empty_code"
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "test_solution.py"
        p.write_text(code.rstrip() + "\n\n" + tests.lstrip() + "\n", encoding="utf-8")
        try:
            res = subprocess.run(
                [sys.executable, str(p)],
                capture_output=True,
                text=True,
                timeout=timeout_s,
                cwd=td,
            )
            if res.returncode == 0:
                return True, ""
            return False, (res.stderr or res.stdout)[-240:]
        except subprocess.TimeoutExpired:
            return False, "timeout"


def build_messages(before: str, instruction: str) -> list[dict[str, str]]:
    user = (
        f"### Current Python File\n```python\n{before.rstrip()}\n```\n\n"
        f"### Edit Instruction\n{instruction.strip()}\n\n"
        "Apply the requested edit cleanly while preserving all existing behavior not changed by the instruction. "
        "Return only the complete updated Python file inside one ```python code block."
    )
    return [
        {
            "role": "system",
            "content": "You are an expert Python engineer. Return only the complete updated Python file in one ```python code block.",
        },
        {"role": "user", "content": user},
    ]


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate model on CanItEdit (descriptive instructions).")
    ap.add_argument("--parquet", type=Path, required=True)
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

    table = pq.read_table(args.parquet)
    all_rows = table.to_pylist()
    splits = make_split_manifest(all_rows, args.parquet.parent / "split_manifest.json")
    rows = [r for r in all_rows if args.split == "all" or splits[str(r["id"])] == args.split]
    if args.limit:
        rows = rows[: args.limit]

    args.results_dir.mkdir(parents=True, exist_ok=True)
    print(f"[canitedit] tag={args.tag} split={args.split} tasks={len(rows)}", flush=True)

    records, latencies, speeds = [], [], []
    infra_errors = 0
    headers = {"Authorization": f"Bearer {args.api_key}"} if args.api_key else {}
    with httpx.Client(timeout=args.timeout, headers=headers) as client:
        for idx, row in enumerate(rows, 1):
            msgs = build_messages(row["before"], row["instruction_descriptive"])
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
            fmt_ok = bool(code.strip())
            passed, test_err = run_python_tests(code, row["tests"]) if fmt_ok else (False, "no_code_block")
            records.append(
                {
                    "id": str(row["id"]),
                    "full_name": row["full_name"],
                    "format_valid": fmt_ok,
                    "passed": passed,
                    "test_error": test_err,
                    "infra_error": err,
                    "latency_s": round(dt, 3),
                    "tok_s": round(tps, 2),
                }
            )
            if idx % 10 == 0 or idx == len(rows):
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
        "records": records,
    }
    ts = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    out_p = args.results_dir / f"{args.tag}_{args.split}_{ts}.json"
    out_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "records"}, indent=2), flush=True)
    print(f"Saved: {out_p}", flush=True)


if __name__ == "__main__":
    main()
