"""Run Knurl Zig evaluation (`pass@1` or interactive `repair@K`)."""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import sys
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval.run_baseline import query_openai_endpoint
from verifier.zig_sandbox import (
    DEFAULT_ZIG_REWARDS_CONFIG,
    ZigTask,
    is_test_file,
    load_zig_rewards_config,
    verify_zig_candidate,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ZIG_DATASET = REPO_ROOT / "data" / "eval_zig_exercism_v1.jsonl"
DEFAULT_ZIG_RESULTS_DIR = REPO_ROOT / "eval" / "results" / "zig"

ZIG_RULES = (
    "Fix Zig 0.14.0 code. Preserve the public API and pass zig test and zig fmt --check. "
    "Keep runtime safety enabled. Avoid C imports, assembly and process exits. "
)
SINGLE_FORMAT = "Return only the complete solution.zig in one zig code block."
ZIG_SYSTEM_PROMPT = ZIG_RULES + SINGLE_FORMAT


def sanitize_zig_diagnostics(text: str) -> str:
    """Keep compiler diagnostics while hiding test excerpts and runtime answers."""
    compiler = re.compile(r"^(?:.*?\.zig:\d+:\d+: )?(?:error|note|warning):")
    runtime = re.compile(
        r"FAIL \(Test\w+\)|eval_tests\.zig:|(?:std\.)?testing\.expect\w*\s*\("
        r"|(?:^\s*|\.\.\.)expected .+, found "
        r"|^=+\s*expected\b"
    )
    headers = []
    lines = []
    test_excerpt = False
    failed = False
    for line in text.splitlines(keepends=True):
        if (match := compiler.match(line)) and not line.startswith(
            "error: the following test command"
        ):
            headers.append(line.rstrip())
            test_excerpt = "eval_tests.zig:" in match[0]
        elif headers and re.search(r": .*eval_tests\.zig:\d+:\d+\s*$", line):
            # A compiler's "referenced by" entry is not a runtime frame.
            test_excerpt = False
        elif test_excerpt:
            # A compiler error in hidden tests can quote a multiline assertion.
            continue
        elif runtime.search(line):
            failed = True
        lines.append(line)

    if failed:
        # Test names and multiline diffs can reveal answers outside the stack frames.
        return "\n".join([*headers, "Runtime test assertion failed in test suite."])
    return "".join(lines)


def build_zig_initial_messages(
    task: ZigTask, disable_thinking: bool = False
) -> list[dict[str, str]]:
    extra_block = ""
    if task.extra_files:
        parts = []
        for path, content in sorted(task.extra_files.items()):
            if is_test_file(path):
                continue
            parts.append(
                f"### File `{path}` (read-only)\n```zig\n{content.strip()}\n```"
            )
        if parts:
            extra_block = "\n\n" + "\n\n".join(parts)

    diag = sanitize_zig_diagnostics(task.compiler_error).strip()[:2400]
    user_prompt = (
        f"{task.description}{extra_block}\n\n"
        f"### Current `solution.zig`\n```zig\n{task.broken_code.strip()}\n```\n\n"
        f"### Diagnostics\n```\n{diag}\n```\n\n"
        f"{SINGLE_FORMAT}"
    )
    if disable_thinking:
        user_prompt = "/no_think\n" + user_prompt
    return [
        {"role": "system", "content": ZIG_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]


def build_zig_feedback_message(
    res_dict: dict[str, Any], output_format: str = SINGLE_FORMAT
) -> str:
    if not res_dict["format_valid"]:
        stage, diag = "Extraction", res_dict["extract_error"]
    elif res_dict["anti_cheat_triggered"]:
        stage, diag = "Anti-cheat", ", ".join(res_dict["anti_cheat_violations"])
    elif not res_dict["compile_pass"]:
        stage = "zig test --test-no-exec"
        diag = sanitize_zig_diagnostics(res_dict["check_stderr"])
    else:
        stage, diag = "Tests", sanitize_zig_diagnostics(res_dict["test_output"])
    return f"{stage} failed. Try again.\n```\n{diag[:2400]}\n```\n{output_format}"


def load_zig_dataset(path: Path, limit: int | None = None) -> list[ZigTask]:
    tasks: list[ZigTask] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            tasks.append(ZigTask.from_dict(json.loads(line)))
            if limit is not None and len(tasks) >= limit:
                break
    return tasks


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Knurl Zig evaluation.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_ZIG_DATASET)
    parser.add_argument(
        "--rewards-config", type=Path, default=DEFAULT_ZIG_REWARDS_CONFIG
    )
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_ZIG_RESULTS_DIR)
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
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--strip-tests",
        action="store_true",
        help="remove self-written top-level tests before grading (use for both arms)",
    )
    args = parser.parse_args()

    if args.max_turns < 1:
        parser.error("--max-turns must be positive")
    tasks = load_zig_dataset(args.dataset, args.limit)
    rewards_cfg = load_zig_rewards_config(args.rewards_config)
    args.results_dir.mkdir(parents=True, exist_ok=True)

    run_tag = args.tag or re.sub(r"[^a-zA-Z0-9._-]+", "_", args.model).strip("_")
    ts_str = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    mode = f"repair{args.max_turns}" if args.max_turns > 1 else "pass1"

    print(
        f"[knurl-zig-eval] model={args.model} tag={run_tag} mode={mode} "
        f"tasks={len(tasks)} url={args.base_url}"
    )

    records: list[dict[str, Any]] = []
    latencies: list[float] = []
    tok_speeds: list[float] = []
    total_cost = 0.0
    infra_errors = 0

    with httpx.Client(timeout=args.timeout) as client:
        for idx, task in enumerate(tasks, 1):
            messages = build_zig_initial_messages(task, args.disable_thinking)
            turn_logs: list[dict[str, Any]] = []
            task_latency = 0.0
            passed = False
            pass1 = False
            compile_pass = False
            strict_clean = False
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
                    infra_err_msg = f"{type(exc).__name__}: {exc}"[:2400]
                    turn_logs.append(
                        {
                            "turn": turn,
                            "infra_error": infra_err_msg[:2400],
                            "raw_output": "",
                            "extracted_code": "",
                        }
                    )
                    break

                task_latency += resp["latency_s"]
                total_cost += resp["cost_usd"]
                if resp["tok_per_s"] > 0:
                    tok_speeds.append(resp["tok_per_s"])

                ver = verify_zig_candidate(
                    task,
                    resp["raw_output"],
                    rewards_config=rewards_cfg,
                    strip_tests=args.strip_tests,
                )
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
                        "strict_clean": ver.strict_clean,
                        "anti_cheat_triggered": ver.anti_cheat_triggered,
                        "anti_cheat_violations": ver.anti_cheat_violations,
                        "reward": ver.reward,
                        "extract_error": ver.extract_error[:2400],
                        "strict_stderr": ver.strict_stderr[:2400],
                        "infra_error": ver.infra_error[:2400],
                        "check_stderr": ver.check_stderr[:2400],
                        "test_output": ver.test_output[:2400],
                        "extracted_code": ver.extracted_code[:8000],
                        "tests_stripped": ver.tests_stripped,
                        "raw_output": resp["raw_output"][:8000],
                    }
                )

                format_valid = ver.format_valid
                compile_pass = ver.compile_pass
                strict_clean = ver.strict_clean
                anti_cheat = anti_cheat or ver.anti_cheat_triggered
                best_reward = max(best_reward, ver.reward)

                if ver.infra_error:
                    infra_errors += 1
                    infra_err_msg = ver.infra_error[:2400]
                    break

                if ver.tests_pass and not ver.anti_cheat_triggered:
                    passed = True
                    if turn == 1:
                        pass1 = True
                    break

                if turn < args.max_turns:
                    messages.append(
                        {"role": "assistant", "content": resp["raw_output"]}
                    )
                    messages.append(
                        {
                            "role": "user",
                            "content": build_zig_feedback_message(ver_d),
                        }
                    )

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
                    "strict_clean": strict_clean,
                    "format_valid": format_valid,
                    "anti_cheat_triggered": anti_cheat,
                    "reward": round(
                        max(best_reward, 0.0) if not anti_cheat else best_reward, 4
                    ),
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
                    f"  [{idx:3d}/{len(tasks)}] compile={n_comp}/{idx} "
                    f"pass={n_pass}/{idx} anti_cheat={n_ac}",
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
            "strict_clean_rate": round(sum(1 for x in items if x["strict_clean"]) / m, 4),
        }

    summary = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "model": args.model,
        "tag": run_tag,
        "dataset": str(args.dataset),
        "mode": mode,
        "max_turns": args.max_turns,
        "strip_tests": args.strip_tests,
        "num_tasks": len(records),
        "format_valid_rate": round(sum(1 for r in records if r["format_valid"]) / n, 4),
        "compile_rate": round(sum(1 for r in records if r["compile_pass"]) / n, 4),
        "pass1_rate": round(sum(1 for r in records if r["pass1"]) / n, 4),
        "pass_rate": round(sum(1 for r in records if r["tests_pass"]) / n, 4),
        "strict_clean_rate": round(sum(1 for r in records if r["strict_clean"]) / n, 4),
        "anti_cheat_rate": round(
            sum(1 for r in records if r["anti_cheat_triggered"]) / n, 4
        ),
        "avg_turns": round(sum(r["turns_used"] for r in records) / n, 3),
        "mean_reward": round(sum(r["reward"] for r in records) / n, 4),
        "median_tok_per_s": round(statistics.median(tok_speeds), 2)
        if tok_speeds
        else 0.0,
        "p50_latency_s": round(statistics.median(latencies), 3) if latencies else 0.0,
        "total_cost_usd": round(total_cost, 6),
        "infra_error_count": infra_errors,
        "infra_errors": infra_errors,
        "by_category": by_cat,
    }

    if args.max_turns > 1:
        summary[f"repair@{args.max_turns}"] = summary["pass_rate"]
    summary["pass@1"] = summary["pass1_rate"]
    out_path = args.results_dir / f"{run_tag}_{mode}_{ts_str}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "records": records}, f, indent=2)

    print(f"\n=== Knurl Zig Eval Summary ({run_tag} · {mode}) ===")
    print(json.dumps(summary, indent=2))
    print(f"Saved: {out_path}")

if __name__ == "__main__":
    main()
