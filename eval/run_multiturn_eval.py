"""Multi-turn compiler-feedback evaluation (`pass@1` -> `pass@2` -> `pass@K`).

Simulates real `knurl fix` usage on `eval_rust_v2.jsonl`:
  - Turn 1: greedy (`temperature=0.0`) single-shot repair from original `cargo check` error.
  - Turn 2..K (only on tasks that failed Turn 1): feeds the model's previous attempt
    plus the EXACT `rustc` / `cargo test` / `clippy` feedback back in a multi-turn
    conversation (`temperature=0.2`), measuring real-world self-correction accuracy,
    latency, and `tok/s`.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.prepare_sft_data import build_prompt_messages, load_jsonl_tasks, load_prompts_config
from verifier.rust_sandbox import DEFAULT_TARGET_DIR, verify_candidate


def call_chat(
    messages: list[dict[str, str]],
    *,
    endpoint: str,
    model: str,
    api_key: str,
    temperature: float,
    max_tokens: int,
    timeout: float,
) -> dict[str, Any]:
    url = f"{endpoint.rstrip('/')}/chat/completions"
    t0 = time.perf_counter()
    with httpx.Client(timeout=timeout) as client:
        resp = client.post(
            url,
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={
                "model": model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
            },
        )
        resp.raise_for_status()
        data = resp.json()
    dt = max(1e-6, time.perf_counter() - t0)
    content = data["choices"][0]["message"]["content"]
    usage = data.get("usage", {})
    comp_toks = int(usage.get("completion_tokens") or max(1, len(content) // 4))
    timings = data.get("timings", {})
    tok_s = float(timings.get("predicted_per_second") or (comp_toks / dt))
    return {
        "content": content,
        "latency_s": round(dt, 3),
        "completion_tokens": comp_toks,
        "tok_s": round(tok_s, 2),
    }


def _feedback_prompt(ver) -> str:
    if not ver.format_valid:
        return (
            f"Your previous response could not be extracted ({ver.extract_error}). "
            "Return ONLY the complete fixed `src/lib.rs` inside a single ```rust code block."
        )
    if ver.anti_cheat_triggered:
        return (
            f"Your previous attempt violated forbidden rules ({ver.anti_cheat_violations}). "
            "Fix the code cleanly without `unsafe`, `todo!()`, `unimplemented!()`, or `#[allow(...)]`. "
            "Return ONLY the complete fixed `src/lib.rs` inside a single ```rust code block."
        )
    if not ver.compile_pass:
        err = (ver.check_stderr or "")[:2400]
        return (
            "Your previous attempt failed `cargo check` with the following compiler error:\n"
            f"```text\n{err}\n```\n\n"
            "Fix the remaining compiler error(s) and return ONLY the complete updated `src/lib.rs` inside a single ```rust code block."
        )
    err = (ver.test_output or "")[:2400]
    return (
        "Your previous attempt compiled, but failed `cargo test` with:\n"
        f"```text\n{err}\n```\n\n"
        "Fix the logic bug so all tests pass and return ONLY the complete updated `src/lib.rs` inside a single ```rust code block."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate 2-turn compiler-feedback repair (`pass@1` vs `pass@K`).")
    parser.add_argument("--dataset", type=Path, default=REPO_ROOT / "data" / "eval_rust_v2.jsonl")
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--endpoint", type=str, default="http://127.0.0.1:18088/v1")
    parser.add_argument("--api-key", type=str, default="local")
    parser.add_argument("--max-turns", type=int, default=2)
    parser.add_argument("--retry-temp", type=float, default=0.2)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--target-dir", type=Path, default=DEFAULT_TARGET_DIR)
    parser.add_argument("--results-dir", type=Path, default=REPO_ROOT / "eval" / "results" / "multiturn")
    args = parser.parse_args()

    prompts_cfg = load_prompts_config()
    tasks = load_jsonl_tasks(args.dataset)
    if args.limit > 0:
        tasks = tasks[: args.limit]

    records: list[dict[str, Any]] = []
    by_cat_t1: dict[str, list[bool]] = defaultdict(list)
    by_cat_final: dict[str, list[bool]] = defaultdict(list)
    all_tps: list[float] = []
    all_total_lat: list[float] = []

    print(f"[multiturn] Evaluating {args.model} on {len(tasks)} tasks (max_turns={args.max_turns}) ...", flush=True)
    for idx, task in enumerate(tasks, 1):
        msgs = build_prompt_messages(task, prompts_cfg)
        turns: list[dict[str, Any]] = []
        total_lat = 0.0
        final_ver = None

        for turn in range(1, args.max_turns + 1):
            temp = 0.0 if turn == 1 else args.retry_temp
            inf = call_chat(
                msgs,
                endpoint=args.endpoint,
                model=args.model,
                api_key=args.api_key,
                temperature=temp,
                max_tokens=args.max_tokens,
                timeout=args.timeout,
            )
            ver = verify_candidate(task, inf["content"], target_dir=args.target_dir, run_clippy=True)
            total_lat += inf["latency_s"]
            all_tps.append(inf["tok_s"])
            turns.append({
                "turn": turn,
                "compile_pass": ver.compile_pass,
                "tests_pass": ver.tests_pass,
                "clippy_clean": ver.clippy_clean,
                "anti_cheat": ver.anti_cheat_triggered,
                "reward": ver.reward,
                "latency_s": inf["latency_s"],
                "tok_s": inf["tok_s"],
            })
            final_ver = ver
            if ver.tests_pass:
                break
            msgs = [*msgs, {"role": "assistant", "content": inf["content"]}, {"role": "user", "content": _feedback_prompt(ver)}]

        t1_pass = turns[0]["tests_pass"]
        final_pass = turns[-1]["tests_pass"]
        by_cat_t1[task.category].append(t1_pass)
        by_cat_final[task.category].append(final_pass)
        all_total_lat.append(total_lat)
        records.append({
            "task_id": task.task_id,
            "category": task.category,
            "error_code": task.error_code,
            "turns_used": len(turns),
            "pass_t1": t1_pass,
            "pass_final": final_pass,
            "clippy_final": final_ver.clippy_clean if final_ver else False,
            "anti_cheat_any": any(t["anti_cheat"] for t in turns),
            "total_latency_s": round(total_lat, 3),
            "turns": turns,
        })
        if idx % 15 == 0 or idx == len(tasks) or (not t1_pass and final_pass):
            tag = "RECOVERED" if (not t1_pass and final_pass) else ("PASS@1" if t1_pass else "FAIL")
            print(
                f"  [{idx:03d}/{len(tasks):03d}] {tag:9s} {task.task_id:24s} "
                f"turns={len(turns)} lat={total_lat:.2f}s",
                flush=True,
            )

    n = len(records)
    summary = {
        "model": args.model,
        "dataset": str(args.dataset),
        "num_tasks": n,
        "max_turns": args.max_turns,
        "feedback_protocol": "interactive_compiler_and_test_feedback",
        "pass@1": round(sum(r["pass_t1"] for r in records) / n * 100, 2),
        f"repair@{args.max_turns}": round(sum(r["pass_final"] for r in records) / n * 100, 2),
        "recovered_by_feedback": sum(1 for r in records if not r["pass_t1"] and r["pass_final"]),
        "clippy_final": round(sum(r["clippy_final"] for r in records) / n * 100, 2),
        "anti_cheat_any": round(sum(r["anti_cheat_any"] for r in records) / n * 100, 2),
        "avg_turns": round(sum(r["turns_used"] for r in records) / n, 2),
        "median_tok_s": round(statistics.median(all_tps), 2),
        "p50_total_latency_s": round(statistics.median(all_total_lat), 3),
        "by_category": {
            cat: {
                "n": len(by_cat_t1[cat]),
                "pass@1": round(sum(by_cat_t1[cat]) / len(by_cat_t1[cat]) * 100, 1),
                f"repair@{args.max_turns}": round(sum(by_cat_final[cat]) / len(by_cat_final[cat]) * 100, 1),
            }
            for cat in sorted(by_cat_t1)
        },
    }

    args.results_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", args.model).strip("_")
    out_path = args.results_dir / f"{ts}_{slug}_repair{args.max_turns}.json"
    out_path.write_text(json.dumps({"model": args.model, "summary": summary, "records": records}, indent=2) + "\n", encoding="utf-8")
    print("\n=== Multi-Turn Compiler-Feedback Summary ===")
    print(json.dumps(summary, indent=2))
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
