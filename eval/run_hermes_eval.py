#!/usr/bin/env python3
"""Evaluate local OpenAI-compatible server against held-out Hermes Agent tasks."""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from dataclasses import asdict
from pathlib import Path
from urllib.parse import urlsplit

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from verifier.hermes_sandbox import HERMES_TOOLS, HermesTask, run_hermes_agent


def _to_xml_tool_response(history: list[dict]) -> list[dict]:
    """Convert role=='tool' messages into user <tool_response> blocks for Gemma 4 XML parity."""
    out: list[dict] = []
    for m in history:
        if m.get("role") == "tool":
            out.append({"role": "user", "content": f"<tool_response>\n{m.get('content', '')}\n</tool_response>"})
        else:
            out.append(m)
    merged: list[dict] = []
    for m in out:
        if merged and merged[-1].get("role") == "user" and m.get("role") == "user":
            merged[-1] = {**merged[-1], "content": f"{merged[-1].get('content', '')}\n\n{m.get('content', '')}"}
        else:
            merged.append(m)
    return merged


def evaluate(
    client: httpx.Client,
    tasks: list[HermesTask],
    model: str,
    output: Path,
    *,
    native: bool = True,
    reasoning_budget: int | None = None,
    lora_scale: float | None = None,
    adapter_id: int = 0,
    xml_tool_response: bool = False,
    tolerant_args: bool = False,
    api_tools: bool = False,
) -> dict:
    latencies: list[float] = []
    results = []
    tokens = 0
    inference = 0.0
    errors = 0
    estimates = 0
    count = 0
    output.mkdir(parents=True, exist_ok=True)
    with (output / "trajectories.jsonl").open("w", encoding="utf8") as stream:
        for task in tasks:
            count += 1
            messages: list[dict] = []

            def respond(history):
                nonlocal messages, tokens, inference, estimates
                messages = history
                max_tok = 2048 + (reasoning_budget if reasoning_budget and reasoning_budget > 0 else 0)
                sent_messages = _to_xml_tool_response(history) if (xml_tool_response and not api_tools) else history
                payload: dict = {
                    "model": model,
                    "messages": sent_messages,
                    "temperature": 0,
                    "max_tokens": max_tok,
                }
                if api_tools or not native:
                    payload["tools"] = HERMES_TOOLS
                if reasoning_budget is not None:
                    payload["reasoning_budget_tokens"] = reasoning_budget
                    payload["chat_template_kwargs"] = {"enable_thinking": reasoning_budget > 0}
                if lora_scale is not None:
                    payload["lora"] = [{"id": adapter_id, "scale": lora_scale}]
                t0 = time.monotonic()
                response = client.post("chat/completions", json=payload)
                response.raise_for_status()
                data = response.json()
                message = data["choices"][0]["message"]
                usage = (data.get("usage") or {}).get("completion_tokens")
                if usage is None:
                    estimates += 1
                    usage = max(1, len(json.dumps(message)) // 4)
                tokens += int(usage)
                inference += time.monotonic() - t0
                return message

            started = time.monotonic()
            try:
                res = run_hermes_agent(task, respond, tolerant_args=tolerant_args, api_tools=api_tools)
                latencies.append(time.monotonic() - started)
                results.append(res)
                record = dict(asdict(res), latency_s=latencies[-1], family=task.family)
            except (httpx.HTTPError, OSError, ValueError, KeyError, IndexError, TypeError, RuntimeError) as exc:
                errors += 1
                record = dict(task_id=task.task_id, family=task.family, infra_error=str(exc), trajectory=messages)
            stream.write(json.dumps(record) + "\n")
            stream.flush()

    steps = sum(r.tool_calls_used for r in results)
    guard_total = sum(r.guard_violations for r in results)
    metrics = {
        "model": model,
        "tasks": count,
        "passed": sum(r.tests_pass for r in results),
        "infra_errors": errors,
        "task_pass_rate": sum(r.tests_pass for r in results) / max(count, 1),
        "tool_call_validity_rate": sum(r.valid_tool_calls for r in results) / max(steps, 1),
        "repaired_tool_calls": sum(getattr(r, "repaired_tool_calls", 0) for r in results),
        "tolerant_args": tolerant_args,
        "api_tools": api_tools,
        "guard_violations": guard_total,
        "guard_violation_rate": guard_total / max(steps, 1),
        "clean_end_rate": sum(r.ended_cleanly for r in results) / max(len(results), 1),
        "avg_steps": steps / max(len(results), 1),
        "tok/s": tokens / inference if inference else 0.0,
        "estimated_token_responses": estimates,
        "p50_latency_s": statistics.median(latencies) if latencies else None,
        "anti_cheat_rate": sum(r.anti_cheat_triggered for r in results) / max(len(results), 1),
        "reasoning_budget": reasoning_budget,
        "lora_scale": lora_scale,
    }
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf8")
    return metrics


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    ap.add_argument("--api-key", default="local")
    ap.add_argument("--tasks", type=Path, default=ROOT / "data/eval_hermes_v1.jsonl")
    ap.add_argument("--output-dir", type=Path, default=ROOT / "eval/results/hermes")
    ap.add_argument("--native", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--reasoning-budget", type=int, default=0)
    ap.add_argument("--lora-scale", type=float, default=None)
    ap.add_argument("--adapter-id", type=int, default=0)
    ap.add_argument("--tag", type=str, default=None)
    ap.add_argument("--xml-tool-response", action="store_true", default=False,
                    help="Send tool outputs as user <tool_response> blocks (required for Gemma 4 XML tool parity).")
    ap.add_argument("--tolerant-args", action="store_true", default=False,
                    help="Normalize top-level recognized tool arguments when 'arguments' is omitted/partial.")
    ap.add_argument("--api-tools", action="store_true", default=False,
                    help="Use server-parsed OpenAI native tools with clean non-XML system prompt & role=tool responses.")
    args = ap.parse_args()

    url = urlsplit(args.base_url)
    if (
        url.scheme not in ("http", "https")
        or url.hostname not in ("localhost", "127.0.0.1", "::1")
        or url.username is not None
        or url.query
        or url.fragment
        or "\\" in args.base_url
    ):
        ap.error("expected loopback inference URL")

    task_fields = {"task_id", "description", "files", "family", "expect_noop"}
    tasks = [
        HermesTask(**{k: v for k, v in json.loads(line).items() if k in task_fields})
        for line in args.tasks.read_text().splitlines()
        if line.strip()
    ]
    run_name = args.tag or str(time.time_ns())
    dest = args.output_dir / run_name
    with httpx.Client(
        base_url=args.base_url,
        timeout=180,
        trust_env=False,
        headers={"Authorization": f"Bearer {args.api_key}"},
    ) as client:
        metrics = evaluate(
            client,
            tasks,
            args.model,
            dest,
            native=args.native,
            reasoning_budget=args.reasoning_budget,
            lora_scale=args.lora_scale,
            adapter_id=args.adapter_id,
            xml_tool_response=args.xml_tool_response,
            tolerant_args=args.tolerant_args,
            api_tools=args.api_tools,
        )
    print(json.dumps(metrics, indent=2))
    print(dest)


if __name__ == "__main__":
    main()
