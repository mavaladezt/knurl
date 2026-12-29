"""Score first attempts and optional blind retries against the held-out catalog."""
import argparse
import json
import os
import sys
from pathlib import Path
from statistics import median

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eval.run_baseline import query_openai_endpoint
from verifier.reviewer_sandbox import (
    RETRY, ReviewTask, initial_messages, metrics, verify_reviewer_candidate,
)


def run(client, tasks, args):
    first, final, speeds, times, errors = [], [], [], [], []
    for t in tasks:
        messages = initial_messages(t)
        attempts = []
        for _ in range(2 if args.repair2 else 1):
            try:
                response = query_openai_endpoint(
                    client, args.base_url, args.api_key, args.model, messages,
                    args.temperature, args.max_tokens,
                    reasoning_budget=getattr(args, "reasoning_budget", None),
                )
                raw = response["raw_output"]
                speeds.append(response["tok_per_s"])
                times.append(response["latency_s"])
            except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError,
                    RuntimeError, AttributeError) as exc:
                errors.append({"task_id": t.task_id, "error": str(exc)})
                break
            result = verify_reviewer_candidate(t, raw)
            attempts.append(result)
            if result.passed:
                break
            messages.extend([{"role": "assistant", "content": raw},
                             {"role": "user", "content": RETRY}])
        if attempts:
            first.append((t, attempts[0]))
            final.append((t, attempts[-1]))
    report = metrics(first)
    report["full_pass@1"] = report.pop("full_pass")
    report.update(
        scored=len(first),
        infra_errors=len(errors),
        errors=errors,
        tok_per_s=median(speeds) if speeds else None,
        p50_latency_s=median(times) if times else None,
        records=[
            {
                "task_id": t.task_id,
                "family_id": t.family_id,
                "language": t.language,
                "expected_verdict": t.expected_verdict,
                "expected_category": t.expected_category,
                "predicted_verdict": r.verdict,
                "format_valid": r.format_valid,
                "verdict_correct": r.verdict_correct,
                "category_correct": r.category_correct,
                "line_correct": r.line_correct,
                "passed": r.passed,
            }
            for t, r in first
        ],
    )
    if args.repair2:
        report["repair@2"] = metrics(final)["full_pass"]
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://localhost:8080/v1")
    parser.add_argument("--api-key", default=os.getenv("OPENAI_API_KEY", "local"))
    parser.add_argument("--model", default="Knurl-Reviewer-14B-v1")
    parser.add_argument("--temperature", type=float, default=0)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--reasoning-budget", type=int, default=None)
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--pass1", action="store_true", help="First attempt (always scored)")
    parser.add_argument("--repair2", action="store_true", help="Also score cumulative success after one retry")
    args = parser.parse_args()
    path = ROOT / "data/eval_reviewer_v1.jsonl"
    tasks = [ReviewTask.from_dict(json.loads(line)) for line in path.read_text().splitlines()]
    with httpx.Client(timeout=args.timeout) as client:
        report = run(client, tasks, args)
    print(json.dumps(report, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if report["infra_errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
