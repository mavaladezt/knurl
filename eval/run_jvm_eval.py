"""Run Knurl JVM evaluation (`pass@1` or interactive `repair@K`)."""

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
from verifier.java_sandbox import (
    DEFAULT_JVM_REWARDS_CONFIG,
    JavaTask,
    is_test_file,
    load_jvm_rewards_config,
    verify_java_candidate,
)
from verifier.kotlin_sandbox import KotlinTask, verify_kotlin_candidate

REPO_ROOT = Path(__file__).resolve().parent.parent
RULES = {
    "java": "Fix Java 21 code. Pass javac -Xlint:all -Werror and java -ea EvalTests.",
    "kotlin": "Fix Kotlin 2.1 code. Pass kotlinc -Werror and java -ea -jar eval.jar.",
}


def output_format(task: JavaTask) -> str:
    lang = "kotlin" if isinstance(task, KotlinTask) else "java"
    return f"Return only the complete {task.solution_filename} in one {lang} code block."


def build_jvm_initial_messages(
    task: JavaTask, disable_thinking: bool = False
) -> list[dict[str, str]]:
    lang = "kotlin" if isinstance(task, KotlinTask) else "java"
    extra_block = ""
    if task.extra_files:
        parts = []
        for path, content in sorted(task.extra_files.items()):
            if is_test_file(path):
                continue
            parts.append(
                f"### File `{path}` (read-only)\n```{lang}\n{content.strip()}\n```"
            )
        if parts:
            extra_block = "\n\n" + "\n\n".join(parts)

    diag = task.compiler_error.strip()[:2400]
    user_prompt = (
        f"{task.description}{extra_block}\n\n"
        f"### Current `{task.solution_filename}`\n```{lang}\n{task.broken_code.strip()}\n```\n\n"
        f"### Diagnostics\n```\n{diag}\n```\n\n"
        f"{output_format(task)}"
    )
    if disable_thinking:
        user_prompt = "/no_think\n" + user_prompt
    system_prompt = (
        f"{RULES[lang]} Preserve the public API. Avoid warning suppression, "
        f"process exits, Unsafe and reflection overrides. {output_format(task)}"
    )
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def build_jvm_feedback_message(
    res_dict: dict[str, Any], output_format: str
) -> str:
    if not res_dict["format_valid"]:
        stage, diag = "Extraction", res_dict["extract_error"]
    elif res_dict["anti_cheat_triggered"]:
        stage, diag = "Anti-cheat", ", ".join(res_dict["anti_cheat_violations"])
    elif not res_dict["compile_pass"]:
        stage, diag = "Compilation", res_dict["check_stderr"]
    else:
        stage, diag = "Tests", res_dict["test_output"]
    return f"{stage} failed. Try again.\n```\n{diag[:2400]}\n```\n{output_format}"


def load_jvm_dataset(path: Path, lang: str, limit: int | None = None) -> list[JavaTask]:
    task_type = KotlinTask if lang == "kotlin" else JavaTask
    tasks: list[JavaTask] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            tasks.append(task_type.from_dict(json.loads(line)))
            if limit is not None and len(tasks) >= limit:
                break
    return tasks


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Knurl JVM evaluation.")
    parser.add_argument("--lang", choices=("java", "kotlin"), required=True)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument(
        "--rewards-config", type=Path, default=DEFAULT_JVM_REWARDS_CONFIG
    )
    parser.add_argument("--results-dir", type=Path)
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
    args = parser.parse_args()

    if args.max_turns < 1:
        parser.error("--max-turns must be positive")
    args.dataset = args.dataset or REPO_ROOT / "data" / f"eval_{args.lang}_v1.jsonl"
    args.results_dir = args.results_dir or REPO_ROOT / "eval" / "results" / args.lang
    verify = verify_java_candidate if args.lang == "java" else verify_kotlin_candidate
    tasks = load_jvm_dataset(args.dataset, args.lang, args.limit)
    rewards_cfg = load_jvm_rewards_config(args.rewards_config)
    args.results_dir.mkdir(parents=True, exist_ok=True)

    run_tag = args.tag or re.sub(r"[^a-zA-Z0-9._-]+", "_", args.model).strip("_")
    ts_str = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    mode = f"repair{args.max_turns}" if args.max_turns > 1 else "pass1"

    print(
        f"[knurl-jvm-eval] model={args.model} tag={run_tag} mode={mode} "
        f"tasks={len(tasks)} url={args.base_url}"
    )

    records: list[dict[str, Any]] = []
    latencies: list[float] = []
    tok_speeds: list[float] = []
    total_cost = 0.0
    infra_errors = 0

    with httpx.Client(timeout=args.timeout) as client:
        for idx, task in enumerate(tasks, 1):
            messages = build_jvm_initial_messages(task, args.disable_thinking)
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

                ver = verify(task, resp["raw_output"], rewards_config=rewards_cfg)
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
                            "content": build_jvm_feedback_message(ver_d, output_format(task)),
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
        "lang": args.lang,
        "tag": run_tag,
        "dataset": str(args.dataset),
        "mode": mode,
        "max_turns": args.max_turns,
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
    out_path = args.results_dir / f"{args.lang}_{run_tag}_{mode}_{ts_str}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "records": records}, f, indent=2)

    print(f"\n=== Knurl JVM Eval Summary ({run_tag} · {mode}) ===")
    print(json.dumps(summary, indent=2))
    print(f"Saved: {out_path}")

if __name__ == "__main__":
    main()
