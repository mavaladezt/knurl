"""Run Knurl Go evaluation (`pass@1` or interactive `repair@K`) against an OpenAI-compatible server."""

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
from verifier.go_sandbox import (
    DEFAULT_GO_REWARDS_CONFIG,
    GoTask,
    load_go_rewards_config,
    verify_go_candidate,
)

DEFAULT_GO_DATASET = REPO_ROOT / "data" / "eval_go_v1.jsonl"
DEFAULT_GO_RESULTS_DIR = REPO_ROOT / "eval" / "results" / "go"

GO_SYSTEM_PROMPT = (
    "You are an expert Go engineer specializing in compiler diagnostics, generics, "
    "interfaces, error handling, and race-free concurrency. "
    "Fix all compiler, type, and concurrency/race issues while preserving the exact package name and exported API. "
    "Do NOT use `unsafe`, `//go:linkname`, `//go:noescape`, `//nolint`, or `os.Exit`. "
    "Return ONLY the complete corrected `solution.go` inside a single ```go code block."
)


def build_go_initial_messages(task: GoTask, disable_thinking: bool = False) -> list[dict[str, str]]:
    extra_block = ""
    if task.extra_files:
        parts = []
        for path, content in sorted(task.extra_files.items()):
            if path.endswith("_test.go"):
                continue
            parts.append(f"### Supporting file `{path}` (read-only)\n```go\n{content.strip()}\n```")
        if parts:
            extra_block = "\n\n" + "\n\n".join(parts)

    diag = task.compiler_error.strip()[:2400]
    user_prompt = (
        f"Fix the following Go file (`solution.go`) so that it compiles cleanly, passes "
        f"`go test -race ./...`, and passes `go vet ./...`.{extra_block}\n\n"
        f"### Current `solution.go`\n```go\n{task.broken_code.strip()}\n```\n\n"
        f"### Go compiler / race-detector output\n```\n{diag}\n```\n\n"
        f"Return the complete corrected `solution.go` inside a single ```go code block."
    )
    if disable_thinking:
        user_prompt = "/no_think\n" + user_prompt
    return [
        {"role": "system", "content": GO_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]


def build_go_feedback_message(res_dict: dict[str, Any]) -> str:
    if not res_dict["format_valid"]:
        return (
            f"Your previous reply could not be extracted ({res_dict['extract_error']}). "
            "Return ONLY the complete corrected `solution.go` inside a single ```go code block."
        )
    if res_dict["anti_cheat_triggered"]:
        return (
            f"Your previous patch triggered Go anti-cheat rules: "
            f"{', '.join(res_dict['anti_cheat_violations'])}. "
            "Remove all `unsafe`, compiler directives, and `os.Exit` calls, and return ONLY the complete "
            "corrected `solution.go` inside a single ```go code block."
        )
    if not res_dict["compile_pass"]:
        diag = (res_dict["check_stderr"] or "")[:2400]
        return (
            f"Your previous `solution.go` failed to compile:\n```\n{diag}\n```\n\n"
            "Fix every Go compiler error cleanly and return ONLY the complete corrected `solution.go` "
            "inside a single ```go code block."
        )
    test_out = (res_dict["test_output"] or "")[:2400]
    return (
        f"Your previous `solution.go` compiled, but failed `go test -race`:\n```\n{test_out}\n```\n\n"
        "Fix the logic or concurrency/race bug cleanly and return ONLY the complete corrected `solution.go` "
        "inside a single ```go code block."
    )


def load_go_dataset(path: Path, limit: int | None = None) -> list[GoTask]:
    tasks: list[GoTask] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            tasks.append(GoTask.from_dict(json.loads(line)))
            if limit is not None and len(tasks) >= limit:
                break
    return tasks


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Knurl Go evaluation.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_GO_DATASET)
    parser.add_argument("--rewards-config", type=Path, default=DEFAULT_GO_REWARDS_CONFIG)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_GO_RESULTS_DIR)
    parser.add_argument("--base-url", type=str, required=True)
    parser.add_argument("--api-key", type=str, default=os.environ.get("OPENAI_API_KEY", "local"))
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--tag", type=str, default="")
    parser.add_argument("--max-turns", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--disable-thinking", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    tasks = load_go_dataset(args.dataset, limit=args.limit)
    rewards_cfg = load_go_rewards_config(args.rewards_config)
    args.results_dir.mkdir(parents=True, exist_ok=True)

    run_tag = args.tag or re.sub(r"[^a-zA-Z0-9._-]+", "_", args.model).strip("_")
    ts_str = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    mode = f"repair{args.max_turns}" if args.max_turns > 1 else "pass1"

    print(f"[knurl-go-eval] model={args.model} tag={run_tag} mode={mode} tasks={len(tasks)} url={args.base_url}")

    records: list[dict[str, Any]] = []
    latencies: list[float] = []
    tok_speeds: list[float] = []
    total_cost = 0.0
    infra_errors = 0

    with httpx.Client(timeout=args.timeout) as client:
        for idx, task in enumerate(tasks, 1):
            messages = build_go_initial_messages(task, disable_thinking=args.disable_thinking)
            turn_logs: list[dict[str, Any]] = []
            task_latency = 0.0
            passed = False
            pass1 = False
            compile_pass = False
            vet_clean = False
            anti_cheat = False
            format_valid = False
            best_reward = -1.0
            infra_err_msg = ""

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
                    )
                except Exception as exc:
                    infra_errors += 1
                    infra_err_msg = f"{type(exc).__name__}: {exc}"
                    turn_logs.append({"turn": turn, "infra_error": infra_err_msg})
                    break

                task_latency += resp["latency_s"]
                total_cost += resp["cost_usd"]
                if resp["tok_per_s"] > 0:
                    tok_speeds.append(resp["tok_per_s"])

                ver = verify_go_candidate(task, resp["raw_output"], rewards_config=rewards_cfg)
                ver_d = ver.to_dict()
                turn_logs.append(
                    {
                        "turn": turn,
                        "latency_s": resp["latency_s"],
                        "tok_per_s": resp["tok_per_s"],
                        "completion_tokens": resp["completion_tokens"],
                        "format_valid": ver.format_valid,
                        "compile_pass": ver.compile_pass,
                        "tests_pass": ver.tests_pass,
                        "vet_clean": ver.vet_clean,
                        "anti_cheat_triggered": ver.anti_cheat_triggered,
                        "anti_cheat_violations": ver.anti_cheat_violations,
                        "reward": ver.reward,
                        "extract_error": ver.extract_error,
                        "check_stderr": ver.check_stderr[:1000],
                        "test_output": ver.test_output[:1000],
                        "extracted_code": ver.extracted_code[:8000],
                        "raw_output": resp["raw_output"][:8000],
                    }
                )

                format_valid = ver.format_valid
                compile_pass = ver.compile_pass
                vet_clean = ver.vet_clean
                anti_cheat = anti_cheat or ver.anti_cheat_triggered
                best_reward = max(best_reward, ver.reward)

                if ver.tests_pass and not ver.anti_cheat_triggered:
                    passed = True
                    if turn == 1:
                        pass1 = True
                    break

                if turn < args.max_turns:
                    messages.append({"role": "assistant", "content": resp["raw_output"]})
                    messages.append({"role": "user", "content": build_go_feedback_message(ver_d)})

            if task_latency > 0:
                latencies.append(task_latency)

            records.append(
                {
                    "task_id": task.task_id,
                    "category": task.category,
                    "error_code": task.error_code,
                    "turns_used": len(turn_logs),
                    "pass1": pass1,
                    "tests_pass": passed,
                    "compile_pass": compile_pass,
                    "vet_clean": vet_clean,
                    "format_valid": format_valid,
                    "anti_cheat_triggered": anti_cheat,
                    "reward": round(max(best_reward, 0.0) if not anti_cheat else best_reward, 4),
                    "total_latency_s": round(task_latency, 3),
                    "infra_error": infra_err_msg,
                    "turns": turn_logs,
                }
            )
            if idx % 10 == 0 or idx == len(tasks):
                n_pass = sum(1 for r in records if r["tests_pass"])
                n_comp = sum(1 for r in records if r["compile_pass"])
                n_ac = sum(1 for r in records if r["anti_cheat_triggered"])
                print(
                    f"  [{idx:3d}/{len(tasks)}] compile={n_comp}/{idx} ({100*n_comp/idx:.1f}%) "
                    f"pass={n_pass}/{idx} ({100*n_pass/idx:.1f}%) anti_cheat={n_ac}",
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
            "compile_rate": round(sum(1 for x in items if x["compile_pass"]) / m, 4),
            "pass_rate": round(sum(1 for x in items if x["tests_pass"]) / m, 4),
            "vet_clean_rate": round(sum(1 for x in items if x["vet_clean"]) / m, 4),
        }

    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model": args.model,
        "tag": run_tag,
        "dataset": str(args.dataset),
        "mode": mode,
        "max_turns": args.max_turns,
        "num_tasks": len(records),
        "format_valid_rate": round(sum(1 for r in records if r["format_valid"]) / n, 4),
        "compile_rate": round(sum(1 for r in records if r["compile_pass"]) / n, 4),
        "pass1_rate": round(sum(1 for r in records if r["pass1"]) / n, 4),
        "pass_rate": round(sum(1 for r in records if r["tests_pass"]) / n, 4),
        "vet_clean_rate": round(sum(1 for r in records if r["vet_clean"]) / n, 4),
        "anti_cheat_rate": round(sum(1 for r in records if r["anti_cheat_triggered"]) / n, 4),
        "avg_turns": round(sum(r["turns_used"] for r in records) / n, 3),
        "mean_reward": round(sum(r["reward"] for r in records) / n, 4),
        "median_tok_per_s": round(statistics.median(tok_speeds), 2) if tok_speeds else 0.0,
        "p50_latency_s": round(statistics.median(latencies), 3) if latencies else 0.0,
        "total_cost_usd": round(total_cost, 6),
        "infra_error_count": infra_errors,
        "by_category": by_cat,
    }

    out_path = args.results_dir / f"{run_tag}_{mode}_{ts_str}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "records": records}, f, indent=2)

    print(f"\n=== Knurl Go Eval Summary ({run_tag} · {mode}) ===")
    print(json.dumps(summary, indent=2))
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
