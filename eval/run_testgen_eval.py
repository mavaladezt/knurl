"""Benchmark first attempts and one feedback retry on the same held-out files."""

import argparse
import json
import os
import sys
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean, median

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eval.run_baseline import query_openai_endpoint
from verifier.testgen_sandbox import (
    EXT,
    TestGenTask,
    initial_messages,
    reference_feedback,
    verify_testgen_candidate,
)


def evaluate(client, t, args):
    messages = initial_messages(t)
    row = {
        "task_id": t.task_id,
        "language": t.language,
        "attempts": [],
        "infra_error": "",
    }
    for _ in range(2 if args.repair2 else 1):
        try:
            response = query_openai_endpoint(
                client,
                args.base_url,
                args.api_key,
                args.model,
                messages,
                args.temperature,
                args.max_tokens,
                reasoning_budget=getattr(args, "reasoning_budget", None),
            )
            raw = response["raw_output"]
            result = verify_testgen_candidate(t, raw)
        except (
            httpx.HTTPError,
            KeyError,
            IndexError,
            ValueError,
            RuntimeError,
            TypeError,
        ) as exc:
            row["infra_error"] = str(exc) or type(exc).__name__
            break
        row["attempts"].append({**response, **asdict(result)})
        # Mutants are hidden: only a format or reference failure may trigger a retry.
        if result.infra_error or result.ref_pass:
            row["infra_error"] = result.infra_error
            break
        messages.extend([{"role": "assistant", "content": raw}, reference_feedback(result)])
    return row


def metrics(rows, repair):
    complete = [r["attempts"] for r in rows if not r["infra_error"]]
    n_total = len(rows)
    stats = {"tasks": n_total, "scored_tasks": len(complete), "infra_errors": n_total - len(complete)}
    if not n_total or not complete:
        return stats
    first = [a[0] for a in complete]
    for key, field in [
        ("format_valid", "format_valid"),
        ("ref_pass_rate", "ref_pass"),
        ("mean_mutation_score", "mutation_score"),
        ("full_kill_pass@1", "tests_pass"),
        ("anti_cheat_rate", "anti_cheat_triggered"),
    ]:
        stats[key] = sum(float(a[field]) for a in first) / n_total
    if repair:
        stats["repair@2"] = sum(bool(a[-1]["tests_pass"]) for a in complete) / n_total
        stats["p50_total_latency_s"] = median(
            sum(x["latency_s"] for x in a) for a in complete
        )
    for key, field in [
        ("tok/s", "tok_per_s"),
        ("p50_latency_s", "latency_s"),
    ]:
        stats[key] = median(a[field] for a in first)
    return stats


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", type=Path, default=ROOT / "data/eval_testgen_v1.jsonl")
    p.add_argument("--base-url", default="http://localhost:8080/v1")
    p.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", "local"))
    p.add_argument("--model", default="Knurl-TestGen-14B-v1")
    p.add_argument("--temperature", type=float, default=0)
    p.add_argument("--max-tokens", type=int, default=8192)
    p.add_argument("--reasoning-budget", type=int, default=None)
    p.add_argument("--langs", nargs="+", choices=EXT, default=list(EXT))
    p.add_argument("--output", type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--pass1", action="store_true")
    mode.add_argument("--repair2", action="store_true")
    args = p.parse_args()
    tasks = [
        TestGenTask.from_dict(json.loads(line))
        for line in args.dataset.read_text().splitlines()
    ]
    with httpx.Client(timeout=600) as client:
        rows = [evaluate(client, t, args) for t in tasks if t.language in args.langs]
    if not rows:
        p.error("no matching tasks")
    report = {
        l: metrics([r for r in rows if r["language"] == l], args.repair2)
        for l in sorted({r["language"] for r in rows})
    }
    report["overall"] = metrics(rows, args.repair2)
    print(json.dumps(report, indent=2))
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%f")
    out = args.output or ROOT / f"eval/results/testgen/{stamp}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "model": args.model,
                "repair2": args.repair2,
                "summary": report,
                "results": rows,
            },
            indent=2,
        )
        + "\n"
    )
    print(out)
    if report["overall"]["infra_errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
