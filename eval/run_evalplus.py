"""EvalPlus (HumanEval+ 164 & MBPP+ 378) external Python regression/capability evaluator."""
from __future__ import annotations

import argparse
import json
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


def extract_code(text: str) -> str:
    m = PY_FENCE_RE.findall(text or "")
    return m[-1] if m else ""


def run_test(code: str, test_code: str, entry_point: str | None, timeout_s: float = 10.0) -> tuple[bool, str]:
    if not code.strip():
        return False, "empty_code"
    tail = f"\ncheck({entry_point})\n" if entry_point else "\n"
    script = code.rstrip() + "\n\n" + test_code.lstrip() + tail
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "eval_run.py"
        p.write_text(script, encoding="utf-8")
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


def build_messages(suite: str, row: dict) -> list[dict[str, str]]:
    if suite == "humanevalplus":
        user = (
            "Complete the following Python function cleanly and accurately. "
            "Return the complete function (including any required imports and the signature) inside one ```python code block.\n\n"
            f"```python\n{row['prompt'].rstrip()}\n```"
        )
    else:
        tests_preview = "\n".join(row["test_list"][:2]) if isinstance(row.get("test_list"), list) else str(row.get("test_list", ""))
        user = (
            f"{row['prompt'].strip()}\n\n"
            f"Example assertions:\n```python\n{tests_preview}\n```\n\n"
            "Return only the complete Python implementation inside one ```python code block."
        )
    return [
        {
            "role": "system",
            "content": "You are an expert Python programmer. Return only clean, exact Python code in one ```python code block.",
        },
        {"role": "user", "content": user},
    ]


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate model on EvalPlus HumanEval+ or MBPP+.")
    ap.add_argument("--suite", choices=["humanevalplus", "mbppplus"], required=True)
    ap.add_argument("--parquet", type=Path, required=True)
    ap.add_argument("--base-url", type=str, required=True)
    ap.add_argument("--model", type=str, required=True)
    ap.add_argument("--tag", type=str, required=True)
    ap.add_argument("--results-dir", type=Path, required=True)
    ap.add_argument("--max-tokens", type=int, default=1536)
    ap.add_argument("--timeout", type=float, default=120.0)
    args = ap.parse_args()

    rows = pq.read_table(args.parquet).to_pylist()
    args.results_dir.mkdir(parents=True, exist_ok=True)
    print(f"[evalplus] suite={args.suite} tag={args.tag} tasks={len(rows)}", flush=True)

    records, latencies, speeds = [], [], []
    infra_errors = 0
    with httpx.Client(timeout=args.timeout) as client:
        for idx, row in enumerate(rows, 1):
            msgs = build_messages(args.suite, row)
            t0 = time.perf_counter()
            raw, tps, err = "", 0.0, ""
            try:
                resp = client.post(
                    f"{args.base_url.rstrip('/')}/chat/completions",
                    json={
                        "model": args.model,
                        "messages": msgs,
                        "temperature": 0.0,
                        "seed": 42,
                        "max_tokens": args.max_tokens,
                    },
                )
                resp.raise_for_status()
                body = resp.json()
                raw = body["choices"][0]["message"]["content"] or ""
                tps = float(body.get("timings", {}).get("predicted_per_second", 0.0) or 0.0)
            except Exception as exc:
                infra_errors += 1
                err = str(exc)[:200]
            dt = time.perf_counter() - t0
            latencies.append(dt)
            if tps > 0:
                speeds.append(tps)

            code = extract_code(raw)
            fmt_ok = bool(code.strip())
            if fmt_ok and args.suite == "humanevalplus":
                # If model returned only body, prepend prompt; if full def, use directly
                ep = row["entry_point"]
                full_code = code if f"def {ep}" in code else (row["prompt"] + "\n" + code)
                passed, terr = run_test(full_code, row["test"], ep)
            elif fmt_ok:
                passed, terr = run_test(code, row["test"], None)
            else:
                passed, terr = False, "no_code_block"

            records.append(
                {
                    "task_id": str(row["task_id"]),
                    "format_valid": fmt_ok,
                    "passed": passed,
                    "test_error": terr,
                    "infra_error": err,
                    "latency_s": round(dt, 3),
                    "tok_s": round(tps, 2),
                }
            )
            if idx % 25 == 0 or idx == len(rows):
                pr = sum(r["passed"] for r in records) / len(records)
                print(
                    f"  [{idx:3d}/{len(rows)}] pass@1={pr*100:5.1f}% p50={statistics.median(latencies):.2f}s "
                    f"tok/s={statistics.median(speeds) if speeds else 0:.1f}",
                    flush=True,
                )

    summary = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "suite": args.suite,
        "tag": args.tag,
        "model": args.model,
        "num_tasks": len(records),
        "pass@1": round(sum(r["passed"] for r in records) / len(records), 4),
        "format_valid_rate": round(sum(r["format_valid"] for r in records) / len(records), 4),
        "infra_errors": infra_errors,
        "p50_latency_s": round(statistics.median(latencies), 3),
        "median_tok_s": round(statistics.median(speeds), 2) if speeds else 0.0,
        "records": records,
    }
    ts = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    out_p = args.results_dir / f"{args.suite}_{args.tag}_{ts}.json"
    out_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "records"}, indent=2), flush=True)
    print(f"Saved: {out_p}", flush=True)


if __name__ == "__main__":
    main()
