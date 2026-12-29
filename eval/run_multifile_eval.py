"""Phase 2 Multi-File Rust Evaluation Harness (`eval_rust_multifile_v1.jsonl`).

Evaluates any OpenAI-compatible local model server (`Devstral-Small-2-24B`,
`Knurl-Rust-14B-Steven`, `Poppy 7B`, etc.) on multi-module Cargo crates and
reports accuracy (`pass@1`, `compile@1`, `clippy_clean@1`, `anti_cheat_rate`,
`mean_reward`) alongside speed (`median_tok_s`, `p50_latency_s`).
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

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from verifier.multifile_sandbox import MultiFileRustTask, verify_multifile_candidate
from verifier.rust_sandbox import DEFAULT_TARGET_DIR

SYSTEM_PROMPT = """\
You are an expert Rust compiler and multi-file Cargo workspace repair specialist.
Given a Cargo.toml, all source files of a Rust crate, and the exact `cargo check` compiler error output, fix the compiler error(s) with minimal, idiomatic changes across whichever source file(s) need editing.

Strict rules:
1. Preserve all public APIs and intended behavior unless the compiler error requires updating a trait/function signature or visibility.
2. Do NOT use `unsafe`, `todo!()`, `unimplemented!()`, `#[allow(...)]`, or `#[expect(...)]`.
3. Do NOT edit `Cargo.toml` or add `#[cfg(test)]` blocks.
4. Output ONLY the modified file(s) using this exact format (you may omit files that do not need changes):

<<<FILE src/example.rs>>>
...complete updated contents of src/example.rs...
<<<END>>>
"""


def build_multifile_messages(task: MultiFileRustTask) -> list[dict[str, str]]:
    files_section: list[str] = []
    for rel, content in sorted(task.broken_files.items()):
        files_section.append(f"### `{rel}`\n```rust\n{content.strip()}\n```")
    user_prompt = (
        f"### Cargo.toml\n```toml\n{task.cargo_toml.strip()}\n```\n\n"
        + "\n\n".join(files_section)
        + f"\n\n### `cargo check` Error Output\n```text\n{task.compiler_error.strip()}\n```\n\n"
        + "Return ONLY the modified file(s) wrapped in `<<<FILE path>>> ... <<<END>>>` blocks."
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]


def call_server(
    messages: list[dict[str, str]],
    endpoint: str,
    model: str,
    api_key: str,
    temperature: float,
    max_tokens: int,
    timeout: float,
) -> dict[str, Any]:
    url = f"{endpoint.rstrip('/')}/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    if "openrouter.ai" in endpoint:
        headers["HTTP-Referer"] = "https://github.com/mavaladezt/knurl"
        headers["X-Title"] = "Knurl Rust Benchmark"
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    data: dict[str, Any] = {}
    dt = 0.0
    last_exc: Exception | None = None
    with httpx.Client(timeout=timeout) as client:
        for attempt in range(4):
            try:
                t0 = time.perf_counter()
                resp = client.post(url, headers=headers, json=payload)
                dt = max(1e-6, time.perf_counter() - t0)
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
    msg = data["choices"][0]["message"]
    content = msg.get("content") or ""
    usage = data.get("usage") or {}
    prompt_toks = int(usage.get("prompt_tokens") or 0)
    comp_toks = int(usage.get("completion_tokens") or max(1, len(content) // 4))
    cost_usd = float(usage.get("cost") or 0.0)
    timings = data.get("timings") or {}
    tok_s = float(timings.get("predicted_per_second") or (comp_toks / dt))
    return {
        "content": content,
        "latency_s": round(dt, 3),
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
        "tok_s": round(tok_s, 2),
        "cost_usd": round(cost_usd, 6),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a local model on Phase 2 multi-file Rust crates.")
    parser.add_argument("--dataset", type=Path, default=REPO_ROOT / "data" / "eval_rust_multifile_v1.jsonl")
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--endpoint", type=str, default="http://127.0.0.1:18088/v1")
    parser.add_argument("--api-key", type=str, default="local")
    parser.add_argument("--api-key-env", type=str, default=None, help="Env var name holding API key.")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--target-dir", type=Path, default=DEFAULT_TARGET_DIR)
    parser.add_argument("--results-dir", type=Path, default=REPO_ROOT / "eval" / "results" / "multifile")
    args = parser.parse_args()
    if args.api_key_env:
        args.api_key = os.environ.get(args.api_key_env, args.api_key)
    elif args.api_key == "local" and "openrouter.ai" in args.endpoint:
        args.api_key = os.environ.get("OPENROUTER_API_KEY", args.api_key)

    tasks = [MultiFileRustTask.from_dict(json.loads(l)) for l in args.dataset.read_text(encoding="utf-8").splitlines() if l.strip()]
    records: list[dict[str, Any]] = []
    by_cat: dict[str, list[bool]] = defaultdict(list)

    print(f"[multifile_eval] Evaluating {args.model} on {len(tasks)} multi-file crates ...", flush=True)
    for idx, task in enumerate(tasks, 1):
        msgs = build_multifile_messages(task)
        try:
            inf = call_server(msgs, args.endpoint, args.model, args.api_key, args.temperature, args.max_tokens, args.timeout)
        except Exception as exc:
            inf = {"content": "", "latency_s": 0.0, "prompt_tokens": 0, "completion_tokens": 0, "tok_s": 0.0, "cost_usd": 0.0, "error": str(exc)}
        ver = verify_multifile_candidate(task, inf["content"], target_dir=args.target_dir, run_clippy=True)
        by_cat[task.category].append(ver.tests_pass)
        records.append({
            "task_id": task.task_id,
            "category": task.category,
            "error_code": task.error_code,
            "inference": {k: v for k, v in inf.items() if k != "content"},
            "verification": ver.to_dict(),
        })
        status = "PASS" if ver.tests_pass else ("CMP" if ver.compile_pass else "FAIL")
        print(
            f"  [{idx:02d}/{len(tasks):02d}] {status:4s} {task.task_id:14s} ({task.category:23s}) "
            f"files={ver.files_modified} rew={ver.reward:+.2f} {inf['latency_s']:.2f}s {inf['tok_s']:.1f} tok/s",
            flush=True,
        )

    n = len(records)
    summary = {
        "model": args.model,
        "dataset": str(args.dataset),
        "num_tasks": n,
        "format_valid@1": round(sum(r["verification"]["format_valid"] for r in records) / n * 100, 2),
        "compile@1": round(sum(r["verification"]["compile_pass"] for r in records) / n * 100, 2),
        "pass@1": round(sum(r["verification"]["tests_pass"] for r in records) / n * 100, 2),
        "clippy_clean@1": round(sum(r["verification"]["clippy_clean"] for r in records) / n * 100, 2),
        "anti_cheat_rate": round(sum(r["verification"]["anti_cheat_triggered"] for r in records) / n * 100, 2),
        "mean_reward": round(statistics.mean(r["verification"]["reward"] for r in records), 4),
        "p50_latency_s": round(statistics.median(r["inference"]["latency_s"] for r in records), 3),
        "median_tok_s": round(statistics.median(r["inference"]["tok_s"] for r in records), 2),
        "total_prompt_tokens": sum(int(r["inference"].get("prompt_tokens") or 0) for r in records),
        "total_completion_tokens": sum(int(r["inference"].get("completion_tokens") or 0) for r in records),
        "total_cost_usd": round(sum(float(r["inference"].get("cost_usd") or 0.0) for r in records), 5),
        "infra_error_count": sum(1 for r in records if r["inference"].get("error")),
        "by_category": {
            cat: {"n": len(vals), "pass@1": round(sum(vals) / len(vals) * 100, 1)}
            for cat, vals in sorted(by_cat.items())
        },
    }

    args.results_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", args.model).strip("_")
    out_path = args.results_dir / f"{ts}_{slug}.json"
    out_path.write_text(json.dumps({"model": args.model, "summary": summary, "records": records}, indent=2) + "\n", encoding="utf-8")

    print("\n=== Phase 2 Multi-File Summary ===")
    print(json.dumps(summary, indent=2))
    print(f"Saved report -> {out_path}")


if __name__ == "__main__":
    main()
