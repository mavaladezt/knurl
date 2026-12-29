"""Run Knurl Rattle evaluation (pass@1 or interactive repair@K)."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import statistics
import sys
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from verifier.rattle_sandbox import (
    RattleTask,
    extract_rattle_code,
    verify_rattle_solution,
)

DEFAULT_RATTLE_DATASET = REPO_ROOT / "data/eval_rattle_v1.jsonl"
DEFAULT_RATTLE_RESULTS_DIR = REPO_ROOT / "eval/results/rattle"


def output_format(task):
    lang = "antt" if task.edit_target.endswith(".antt") else "rattle"
    return f"Return only the complete {task.edit_target} in one {lang} code block."


def build_rattle_initial_messages(task: RattleTask, disable_thinking=False, *, tactic_doc: str = ""):
    fmt = output_format(task)
    system = (
        "Write verified Rattle and AnTT. Preserve the public API and required contracts. "
        + fmt
    )
    parts = []
    if tactic_doc.strip():
        parts.append("### Rattle & AnTT Tactic Reference\n" + tactic_doc.strip())
    parts.append(task.prompt)
    for path, code in task.files().items():
        if code:
            lang = "antt" if path.endswith(".antt") else "rattle"
            label = "Current" if path == task.edit_target else "Read-only"
            parts.append(f"### {label} `{path}`\n```{lang}\n{code.strip()}\n```")
    current = task.files()[task.edit_target]
    visible = [lock for lock in task.locked_snippets if not current or lock in current]
    if visible:
        parts.append("Keep these snippets unchanged:\n" + "\n".join(visible))
    user = "\n\n".join([*parts, fmt])
    # Omit model-specific /no_think prose when using standardized shared tactic documentation.
    prefix = "/no_think\n" if (disable_thinking and not tactic_doc.strip()) else ""
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": prefix + user},
    ]


def load_rattle_dataset(path, limit=None):
    with path.open(encoding="utf-8") as stream:
        return [
            RattleTask.from_dict(json.loads(line)) for line in stream if line.strip()
        ][:limit]


def rates(rows):
    n = len(rows) or 1
    return {
        key: round(sum(row[field] for row in rows) / n, 4)
        for key, field in (
            ("pass1_rate", "pass1"),
            ("pass_rate", "tests_pass"),
            ("prove_rate", "proved"),
            ("compile_rate", "compile_pass"),
            ("anti_cheat_rate", "anti_cheat_triggered"),
            ("format_valid_rate", "format_valid"),
            ("mean_reward", "reward"),
            ("avg_turns", "turns_used"),
        )
    }


def main():
    import httpx

    from eval.run_baseline import query_openai_endpoint

    parser = argparse.ArgumentParser(description="Run Knurl Rattle evaluation.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_RATTLE_DATASET)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RATTLE_RESULTS_DIR)
    parser.add_argument("--base-url", type=str, required=True)
    parser.add_argument(
        "--api-key", type=str, default=os.environ.get("OPENAI_API_KEY", "local")
    )
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--tag", type=str, default="")
    parser.add_argument("--max-turns", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--disable-thinking", action="store_true")
    parser.add_argument("--tactic-doc", type=Path, default=None,
                        help="Optional frozen 1-page Rattle/AnTT tactic reference injected identically for every model.")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    tactic_doc_text = ""
    tactic_doc_sha256 = None
    if args.tactic_doc is not None:
        raw_doc = args.tactic_doc.read_bytes()
        tactic_doc_sha256 = hashlib.sha256(raw_doc).hexdigest()
        tactic_doc_text = raw_doc.decode("utf-8")

    if args.max_turns < 1:
        parser.error("--max-turns must be positive")
    tasks = load_rattle_dataset(args.dataset, args.limit)
    args.results_dir.mkdir(parents=True, exist_ok=True)

    run_tag = args.tag or re.sub(r"[^a-zA-Z0-9._-]+", "_", args.model).strip("_")
    ts_str = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    mode = f"repair{args.max_turns}" if args.max_turns > 1 else "pass1"

    print(
        f"[knurl-rattle-eval] model={args.model} tag={run_tag} mode={mode} "
        f"tasks={len(tasks)} url={args.base_url}"
    )

    records = []
    speeds, latencies = [], []
    total_cost = 0.0
    groups = defaultdict(list)
    with httpx.Client(timeout=args.timeout) as client:
        for task in tasks:
            messages = build_rattle_initial_messages(task, args.disable_thinking, tactic_doc=tactic_doc_text)
            logs = []
            latency = 0.0
            for turn in range(1, args.max_turns + 1):
                try:
                    resp = query_openai_endpoint(
                        client,
                        args.base_url,
                        args.api_key,
                        args.model,
                        messages,
                        temperature=args.temperature,
                        max_tokens=args.max_tokens,
                        reasoning_budget=0 if args.disable_thinking else None,
                    )
                except (
                    httpx.HTTPError,
                    ValueError,
                    RuntimeError,
                    KeyError,
                    IndexError,
                    TypeError,
                ) as exc:
                    logs.append(
                        {
                            "turn": turn,
                            "infra_error": str(exc)[:2400],
                            "raw_output": "",
                            "extracted_code": "",
                        }
                    )
                    break
                latency += resp["latency_s"]
                total_cost += resp["cost_usd"]
                if resp["tok_per_s"] > 0:
                    speeds.append(resp["tok_per_s"])
                raw = resp["raw_output"]
                code = extract_rattle_code(raw, task.edit_target)
                result = verify_rattle_solution(task, code)
                logs.append(
                    dict(
                        result.to_dict(),
                        turn=turn,
                        format_valid=bool(code),
                        latency_s=resp["latency_s"],
                        tok_per_s=resp["tok_per_s"],
                        completion_tokens=resp["completion_tokens"],
                        extracted_code=code,
                        raw_output=raw,
                        diagnostics=result.diagnostics[:4000],
                    )
                )
                if result.passed or result.infra_error:
                    break
                feedback = f"Verification failed. Try again.\n```\n{result.diagnostics[:2400]}\n```\n"
                messages.extend(
                    [
                        {"role": "assistant", "content": raw},
                        {"role": "user", "content": feedback + output_format(task)},
                    ]
                )
            if latency:
                latencies.append(latency)
            last = logs[-1]
            record = {
                "task_id": task.task_id,
                "category": task.category,
                "family": task.family,
                "turns_used": len(logs),
                "pass1": logs[0].get("passed", False),
                "tests_pass": last.get("passed", False),
                "proved": last.get("proved", False),
                "compile_pass": last.get("compiled", False),
                "format_valid": last.get("format_valid", False),
                "anti_cheat_triggered": any(t.get("anti_cheat") for t in logs),
                "reward": max(t.get("reward", 0.0) for t in logs),
                "total_latency_s": round(latency, 3),
                "infra_error": last["infra_error"],
                "turns": logs,
            }
            records.append(record)
            groups[task.category].append(record)
            if len(records) % 10 == 0:
                print(
                    f"  {len(records)}/{len(tasks)} pass={rates(records)['pass_rate']}",
                    flush=True,
                )

    errors = sum(bool(r["infra_error"]) for r in records)
    summary = dict(
        rates(records),
        timestamp_utc=datetime.now(UTC).isoformat(),
        model=args.model,
        tag=run_tag,
        dataset=str(args.dataset),
        mode=mode,
        max_turns=args.max_turns,
        num_tasks=len(records),
        median_tok_per_s=round(statistics.median(speeds or [0]), 2),
        p50_latency_s=round(statistics.median(latencies or [0]), 3),
        total_cost_usd=round(total_cost, 6),
        infra_error_count=errors,
        infra_errors=errors,
        tactic_doc=str(args.tactic_doc) if args.tactic_doc else None,
        tactic_doc_sha256=tactic_doc_sha256,
        by_category={
            k: dict(rates(v), count=len(v)) for k, v in sorted(groups.items())
        },
    )
    summary["pass@1"] = summary["pass1_rate"]
    if args.max_turns >= 2:
        summary["repair@2"] = round(
            sum(any(t.get("passed", False) for t in r["turns"][:2]) for r in records)
            / (len(records) or 1),
            4,
        )
        summary[f"repair@{args.max_turns}"] = summary["pass_rate"]
    path = args.results_dir / f"{run_tag}_{mode}_{ts_str}.json"
    path.write_text(
        json.dumps(
            {"summary": summary, "records": records}, indent=2, ensure_ascii=False
        )
    )
    print(json.dumps(summary, indent=2))
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
