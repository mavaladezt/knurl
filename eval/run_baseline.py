"""Run Knurl Milestone 1 baseline evaluation against a local OpenAI-compatible server.

Measures:
  - format_valid@1
  - compile@1
  - pass@1
  - clippy_clean@1
  - anti_cheat_rate
  - mean_reward
  - median tok/s & p50 latency

Saves timestamped JSON report + per-task failure logs to `eval/results/`.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from verifier.rust_sandbox import (
    DEFAULT_REWARDS_CONFIG,
    DEFAULT_TARGET_DIR,
    RustTask,
    load_rewards_config,
    verify_candidate,
)

DEFAULT_MODELS_CONFIG = REPO_ROOT / "configs" / "models.yaml"
DEFAULT_DATASET = REPO_ROOT / "data" / "eval_rust_v1.jsonl"
DEFAULT_RESULTS_DIR = REPO_ROOT / "eval" / "results"


def load_dataset(path: Path, limit: int | None = None) -> list[RustTask]:
    tasks: list[RustTask] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            tasks.append(RustTask.from_dict(json.loads(line)))
            if limit is not None and len(tasks) >= limit:
                break
    return tasks


def load_models_config(path: Path = DEFAULT_MODELS_CONFIG) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_messages(task: RustTask, prompts_cfg: dict[str, str], disable_thinking: bool = False) -> list[dict[str, str]]:
    system_prompt = prompts_cfg["system"].strip()
    user_prompt = prompts_cfg["user_template"].format(
        cargo_toml=task.cargo_toml.strip(),
        broken_code=task.broken_code.strip(),
        compiler_error=task.compiler_error.strip(),
    ).strip()
    if disable_thinking:
        user_prompt = "/no_think\n" + user_prompt
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def query_openai_endpoint(
    client: httpx.Client,
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, str]],
    temperature: float,
    max_tokens: int,
    reasoning_budget: int | None = None,
) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/chat/completions"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }
    if "openrouter.ai" in base_url:
        headers["HTTP-Referer"] = "https://github.com/mavaladezt/knurl"
        headers["X-Title"] = "Knurl Rust Benchmark"
    eff_max_tokens = max_tokens + (reasoning_budget if reasoning_budget and reasoning_budget > 0 else 0)
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": eff_max_tokens,
    }
    if reasoning_budget is not None:
        payload["reasoning_budget_tokens"] = int(reasoning_budget)
        payload["chat_template_kwargs"] = {"enable_thinking": int(reasoning_budget) > 0}
    last_exc: Exception | None = None
    for attempt in range(4):
        try:
            t0 = time.perf_counter()
            resp = client.post(url, headers=headers, json=payload)
            latency_s = time.perf_counter() - t0
            if resp.status_code in (429, 500, 502, 503, 504) and attempt < 3:
                time.sleep(2.0 * (2**attempt))
                continue
            resp.raise_for_status()
            data = resp.json()
            break
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            last_exc = exc
            if attempt < 3:
                time.sleep(2.0 * (2**attempt))
                continue
            raise
    else:
        raise last_exc or RuntimeError("Request failed after retries")

    choice = data["choices"][0]["message"]
    content = choice.get("content") or ""
    reasoning = choice.get("reasoning_content") or choice.get("reasoning") or ""
    usage = data.get("usage") or {}
    completion_tokens = int(usage.get("completion_tokens") or 0)
    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    cost_usd = float(usage.get("cost") or 0.0)

    # Prefer server-reported timings (llama.cpp exposes timings.predicted_per_second / prompt_per_second)
    timings = data.get("timings") or {}
    if timings.get("predicted_per_second"):
        tok_per_s = float(timings["predicted_per_second"])
    elif completion_tokens > 0 and latency_s > 0:
        tok_per_s = completion_tokens / latency_s
    else:
        tok_per_s = 0.0

    prompt_tok_per_s = float(timings.get("prompt_per_second") or 0.0)
    predicted_ms = float(timings.get("predicted_ms") or 0.0)
    prompt_ms = float(timings.get("prompt_ms") or 0.0)

    return {
        "raw_output": content,
        "latency_s": round(latency_s, 3),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "tok_per_s": round(tok_per_s, 2),
        "prompt_tok_per_s": round(prompt_tok_per_s, 2),
        "prompt_ms": round(prompt_ms, 1),
        "predicted_ms": round(predicted_ms, 1),
        "reasoning_chars": len(reasoning),
        "cost_usd": round(cost_usd, 6),
    }


def summarize_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(records)
    if n == 0:
        return {}

    def pct(key: str) -> float:
        return round(100.0 * sum(1 for r in records if r["verification"][key]) / n, 2)

    latencies = sorted(r["inference"]["latency_s"] for r in records if r["inference"]["latency_s"] > 0)
    speeds = sorted(r["inference"]["tok_per_s"] for r in records if r["inference"]["tok_per_s"] > 0)
    prompt_speeds = sorted(
        r["inference"].get("prompt_tok_per_s", 0.0)
        for r in records
        if r["inference"].get("prompt_tok_per_s", 0.0) > 0
    )
    comp_tokens = [r["inference"]["completion_tokens"] for r in records if r["inference"]["completion_tokens"] > 0]
    rewards = [r["verification"]["reward"] for r in records]

    def percentile(sorted_vals: list[float], p: float) -> float:
        if not sorted_vals:
            return 0.0
        idx = min(len(sorted_vals) - 1, max(0, int(round((p / 100.0) * (len(sorted_vals) - 1)))))
        return sorted_vals[idx]

    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_cat[r["category"]].append(r)

    category_summary = {}
    for cat, items in sorted(by_cat.items()):
        m = len(items)
        category_summary[cat] = {
            "count": m,
            "format_valid@1": round(100.0 * sum(1 for x in items if x["verification"]["format_valid"]) / m, 2),
            "compile@1": round(100.0 * sum(1 for x in items if x["verification"]["compile_pass"]) / m, 2),
            "pass@1": round(100.0 * sum(1 for x in items if x["verification"]["tests_pass"]) / m, 2),
            "clippy_clean@1": round(100.0 * sum(1 for x in items if x["verification"]["clippy_clean"]) / m, 2),
        }

    return {
        "num_tasks": n,
        "format_valid@1": pct("format_valid"),
        "compile@1": pct("compile_pass"),
        "pass@1": pct("tests_pass"),
        "clippy_clean@1": pct("clippy_clean"),
        "anti_cheat_rate": pct("anti_cheat_triggered"),
        "mean_reward": round(statistics.mean(rewards), 4),
        "p50_latency_s": round(statistics.median(latencies), 3) if latencies else 0.0,
        "p95_latency_s": round(percentile(latencies, 95), 3) if latencies else 0.0,
        "median_tok_s": round(statistics.median(speeds), 2) if speeds else 0.0,
        "mean_tok_s": round(statistics.mean(speeds), 2) if speeds else 0.0,
        "min_tok_s": round(min(speeds), 2) if speeds else 0.0,
        "max_tok_s": round(max(speeds), 2) if speeds else 0.0,
        "median_prompt_tok_s": round(statistics.median(prompt_speeds), 2) if prompt_speeds else 0.0,
        "median_completion_tokens": round(statistics.median(comp_tokens), 1) if comp_tokens else 0.0,
        "total_prompt_tokens": sum(int(r["inference"].get("prompt_tokens") or 0) for r in records),
        "total_completion_tokens": sum(int(r["inference"].get("completion_tokens") or 0) for r in records),
        "total_cost_usd": round(sum(float(r["inference"].get("cost_usd") or 0.0) for r in records), 5),
        "infra_error_count": sum(1 for r in records if r["inference"].get("error")),
        "by_category": category_summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Knurl Rust baseline evaluation.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--model", type=str, default="local-model", help="Model ID sent to endpoint.")
    parser.add_argument("--endpoint", type=str, default="http://127.0.0.1:8080/v1", help="OpenAI-compatible base URL.")
    parser.add_argument("--api-key", type=str, default="local")
    parser.add_argument("--api-key-env", type=str, default=None, help="Env var name holding API key (e.g. OPENROUTER_API_KEY).")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--limit", type=int, default=None, help="Only run first N tasks.")
    parser.add_argument("--disable-thinking", action="store_true", help="Prepend /no_think for Qwen3 thinking models.")
    parser.add_argument("--no-clippy", action="store_true", help="Skip cargo clippy check.")
    parser.add_argument("--target-dir", type=Path, default=DEFAULT_TARGET_DIR)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument(
        "--dry-run-reference",
        action="store_true",
        help="Verify dataset reference solutions without calling an LLM endpoint.",
    )
    args = parser.parse_args()
    if args.api_key_env:
        args.api_key = os.environ.get(args.api_key_env, args.api_key)
    elif args.api_key == "local" and "openrouter.ai" in args.endpoint:
        args.api_key = os.environ.get("OPENROUTER_API_KEY", args.api_key)

    models_cfg = load_models_config()
    rewards_cfg = load_rewards_config(DEFAULT_REWARDS_CONFIG)
    prompts_cfg = models_cfg["prompts"]["rust_repair"]
    tasks = load_dataset(args.dataset, limit=args.limit)

    if not tasks:
        raise SystemExit(f"No tasks found in {args.dataset}")

    records: list[dict[str, Any]] = []
    run_started = datetime.now(timezone.utc)
    label = "reference_dry_run" if args.dry_run_reference else args.model
    print(f"Running Knurl eval: model={label}, tasks={len(tasks)}, endpoint={args.endpoint}")

    with httpx.Client(timeout=args.timeout) as client:
        for idx, task in enumerate(tasks, start=1):
            if args.dry_run_reference:
                inf = {
                    "raw_output": f"```rust\n{task.reference_solution}\n```",
                    "latency_s": 0.0,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "tok_per_s": 0.0,
                }
            else:
                messages = build_messages(task, prompts_cfg, disable_thinking=args.disable_thinking)
                try:
                    inf = query_openai_endpoint(
                        client=client,
                        base_url=args.endpoint,
                        api_key=args.api_key,
                        model=args.model,
                        messages=messages,
                        temperature=args.temperature,
                        max_tokens=args.max_tokens,
                    )
                except Exception as exc:
                    inf = {
                        "raw_output": "",
                        "latency_s": 0.0,
                        "prompt_tokens": 0,
                        "completion_tokens": 0,
                        "tok_per_s": 0.0,
                        "error": str(exc),
                    }

            ver = verify_candidate(
                task,
                inf["raw_output"],
                rewards_config=rewards_cfg,
                target_dir=args.target_dir,
                run_clippy=not args.no_clippy,
            )

            status = "PASS" if ver.tests_pass else ("COMPILE" if ver.compile_pass else "FAIL")
            if ver.anti_cheat_triggered:
                status = f"CHEAT({','.join(ver.anti_cheat_violations)})"

            print(
                f"  [{idx:02d}/{len(tasks)}] {task.task_id:14s} {task.error_code:5s} "
                f"{status:10s} clippy={int(ver.clippy_clean)} reward={ver.reward:+.2f} "
                f"lat={inf['latency_s']:.2f}s tok/s={inf['tok_per_s']:.1f}"
            )

            records.append(
                {
                    "task_id": task.task_id,
                    "category": task.category,
                    "error_code": task.error_code,
                    "inference": inf,
                    "verification": ver.to_dict(),
                }
            )

    summary = summarize_records(records)
    report = {
        "timestamp_utc": run_started.isoformat(),
        "model": label,
        "endpoint": "dry-run-reference" if args.dry_run_reference else args.endpoint,
        "dataset": str(args.dataset),
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "summary": summary,
        "records": records,
    }

    args.results_dir.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", label).strip("_")
    ts = run_started.strftime("%Y%m%dT%H%M%SZ")
    out_file = args.results_dir / f"{ts}_{slug}.json"
    out_file.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== SUMMARY ===")
    print(f"  format_valid@1 : {summary['format_valid@1']:6.2f}%")
    print(f"  compile@1      : {summary['compile@1']:6.2f}%")
    print(f"  pass@1         : {summary['pass@1']:6.2f}%")
    print(f"  clippy_clean@1 : {summary['clippy_clean@1']:6.2f}%")
    print(f"  anti_cheat     : {summary['anti_cheat_rate']:6.2f}%")
    print(f"  mean_reward    : {summary['mean_reward']:+.4f}")
    print(f"  p50 / p95 lat  : {summary['p50_latency_s']:.3f}s / {summary['p95_latency_s']:.3f}s")
    print(
        f"  decode tok/s   : median={summary['median_tok_s']:.2f}  mean={summary['mean_tok_s']:.2f}  "
        f"(min={summary['min_tok_s']:.2f}, max={summary['max_tok_s']:.2f})"
    )
    print(f"  prefill tok/s  : median={summary['median_prompt_tok_s']:.2f}")
    print(f"  median out tok : {summary['median_completion_tokens']:.1f}")
    print("  by_category:")
    for cat, stats in summary["by_category"].items():
        print(
            f"    {cat:18s} (n={stats['count']:2d}): "
            f"compile={stats['compile@1']:5.1f}%  pass={stats['pass@1']:5.1f}%  clippy={stats['clippy_clean@1']:5.1f}%"
        )
    print(f"\nSaved full report -> {out_file}")


if __name__ == "__main__":
    main()
