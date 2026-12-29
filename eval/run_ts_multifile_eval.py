"""Run Knurl multi-file TypeScript workspace evaluation against an OpenAI-compatible server."""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.run_baseline import query_openai_endpoint
from verifier.ts_multifile_sandbox import (
    TsMultiFileTask,
    verify_ts_multifile_candidate,
)
from verifier.ts_sandbox import DEFAULT_TS_REWARDS_CONFIG, load_ts_rewards_config

DEFAULT_DATASET = REPO_ROOT / "data" / "eval_ts_multifile_v1.jsonl"
DEFAULT_RESULTS_DIR = REPO_ROOT / "eval" / "results" / "ts_multifile"

TS_MF_SYSTEM_PROMPT = (
    "You are an expert TypeScript engineer specializing in multi-file strict TypeScript projects. "
    "Fix all cross-module compiler errors while preserving public exports and runtime behavior. "
    "Do NOT use `any`, `as any`, `as unknown as`, `@ts-ignore`, `@ts-expect-error`, or `@ts-nocheck`. "
    "Output ONLY the modified files using exact `<<<FILE: src/path.ts>>>` headers followed by the full file contents."
)


def build_ts_mf_messages(task: TsMultiFileTask, disable_thinking: bool = False) -> list[dict[str, str]]:
    files_blob = []
    for path, content in sorted(task.broken_files.items()):
        files_blob.append(f"<<<FILE: {path}>>>\n```ts\n{content.strip()}\n```")
    user_prompt = (
        "Fix the TypeScript compilation errors across this multi-file project.\n\n"
        + "\n\n".join(files_blob)
        + f"\n\n### TypeScript compiler output (`tsc --noEmit`)\n```\n{task.compiler_error.strip()}\n```\n\n"
        "Return each modified file in full using `<<<FILE: src/path.ts>>>` headers (no extra prose)."
    )
    if disable_thinking:
        user_prompt = "/no_think\n" + user_prompt
    return [
        {"role": "system", "content": TS_MF_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]


def load_dataset(path: Path, limit: int | None = None) -> list[TsMultiFileTask]:
    tasks: list[TsMultiFileTask] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            tasks.append(TsMultiFileTask.from_dict(json.loads(line)))
            if limit is not None and len(tasks) >= limit:
                break
    return tasks


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Knurl multi-file TypeScript evaluation.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--rewards-config", type=Path, default=DEFAULT_TS_REWARDS_CONFIG)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--base-url", type=str, required=True)
    parser.add_argument("--api-key", type=str, default=os.environ.get("OPENAI_API_KEY", "local"))
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--tag", type=str, default="")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=3072)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--disable-thinking", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    tasks = load_dataset(args.dataset, limit=args.limit)
    rewards_cfg = load_ts_rewards_config(args.rewards_config)
    args.results_dir.mkdir(parents=True, exist_ok=True)

    run_tag = args.tag or re.sub(r"[^a-zA-Z0-9._-]+", "_", args.model).strip("_")
    ts_str = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

    print(f"[knurl-ts-mf] model={args.model} tag={run_tag} tasks={len(tasks)} url={args.base_url}")

    records: list[dict[str, Any]] = []
    latencies: list[float] = []
    tok_speeds: list[float] = []
    total_cost = 0.0
    infra_errors = 0

    with httpx.Client(timeout=args.timeout) as client:
        for idx, task in enumerate(tasks, 1):
            messages = build_ts_mf_messages(task, disable_thinking=args.disable_thinking)
            try:
                resp = query_openai_endpoint(
                    client,
                    args.base_url,
                    args.api_key,
                    args.model,
                    messages,
                    temperature=args.temperature,
                    max_tokens=args.max_tokens,
                )
            except Exception as exc:
                infra_errors += 1
                records.append(
                    {
                        "task_id": task.task_id,
                        "category": task.category,
                        "format_valid": False,
                        "compile_pass": False,
                        "tests_pass": False,
                        "strict_clean": False,
                        "anti_cheat_triggered": False,
                        "reward": 0.0,
                        "latency_s": 0.0,
                        "infra_error": f"{type(exc).__name__}: {exc}",
                    }
                )
                continue

            latencies.append(resp["latency_s"])
            total_cost += resp["cost_usd"]
            if resp["tok_per_s"] > 0:
                tok_speeds.append(resp["tok_per_s"])

            ver = verify_ts_multifile_candidate(task, resp["raw_output"], rewards_config=rewards_cfg)
            records.append(
                {
                    "task_id": task.task_id,
                    "category": task.category,
                    "format_valid": ver.format_valid,
                    "compile_pass": ver.compile_pass,
                    "tests_pass": ver.tests_pass,
                    "strict_clean": ver.strict_clean,
                    "anti_cheat_triggered": ver.anti_cheat_triggered,
                    "anti_cheat_violations": ver.anti_cheat_violations,
                    "reward": ver.reward,
                    "extract_error": ver.extract_error,
                    "latency_s": resp["latency_s"],
                    "tok_per_s": resp["tok_per_s"],
                    "check_stderr": ver.check_stderr[:1000],
                    "test_output": ver.test_output[:1000],
                    "infra_error": "",
                }
            )
            if idx % 5 == 0 or idx == len(tasks):
                n_pass = sum(1 for r in records if r["tests_pass"])
                n_fmt = sum(1 for r in records if r["format_valid"])
                print(
                    f"  [{idx:2d}/{len(tasks)}] fmt={n_fmt}/{idx} pass={n_pass}/{idx} ({100*n_pass/idx:.1f}%)",
                    flush=True,
                )

    n = len(records) or 1
    by_cat: dict[str, dict[str, Any]] = {}
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        groups[r["category"]].append(r)
    for cat, items in sorted(groups.items()):
        m = len(items)
        by_cat[cat] = {
            "count": m,
            "format_valid_rate": round(sum(1 for x in items if x["format_valid"]) / m, 4),
            "compile_rate": round(sum(1 for x in items if x["compile_pass"]) / m, 4),
            "pass_rate": round(sum(1 for x in items if x["tests_pass"]) / m, 4),
        }

    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model": args.model,
        "tag": run_tag,
        "dataset": str(args.dataset),
        "num_tasks": len(records),
        "format_valid_rate": round(sum(1 for r in records if r["format_valid"]) / n, 4),
        "compile_rate": round(sum(1 for r in records if r["compile_pass"]) / n, 4),
        "pass_rate": round(sum(1 for r in records if r["tests_pass"]) / n, 4),
        "strict_clean_rate": round(sum(1 for r in records if r["strict_clean"]) / n, 4),
        "anti_cheat_rate": round(sum(1 for r in records if r["anti_cheat_triggered"]) / n, 4),
        "mean_reward": round(sum(r["reward"] for r in records) / n, 4),
        "median_tok_per_s": round(statistics.median(tok_speeds), 2) if tok_speeds else 0.0,
        "p50_latency_s": round(statistics.median(latencies), 3) if latencies else 0.0,
        "total_cost_usd": round(total_cost, 6),
        "infra_error_count": infra_errors,
        "by_category": by_cat,
    }

    out_path = args.results_dir / f"{run_tag}_multifile_{ts_str}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "records": records}, f, indent=2)

    print(f"\n=== Knurl TS Multi-File Summary ({run_tag}) ===")
    print(json.dumps(summary, indent=2))
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
