#!/usr/bin/env python3
"""Evaluate local OpenAI-compatible server against OpenClaw & pi coding tasks."""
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
from verifier.openclaw_sandbox import PROFILES, OpenClawTask, run_openclaw_agent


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
    tasks: list[OpenClawTask],
    model: str,
    output: Path,
    *,
    native: bool = True,
    reasoning_budget: int | None = None,
    lora_scale: float | None = None,
    adapter_id: int = 0,
    xml_tool_response: bool = False,
    verify_gate: bool = False,
    recoverable_denials: bool = False,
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
                sent_messages = _to_xml_tool_response(history) if xml_tool_response else history
                payload: dict = {
                    "model": model,
                    "messages": sent_messages,
                    "temperature": 0,
                    "max_tokens": max_tok,
                }
                if not native:
                    payload["tools"] = PROFILES[task.profile]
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
                res = run_openclaw_agent(
                    task, respond, verify_gate=verify_gate, recoverable_denials=recoverable_denials
                )
                latencies.append(time.monotonic() - started)
                results.append(res)
                record = dict(asdict(res), latency_s=latencies[-1], family=task.family)
            except (httpx.HTTPError, OSError, ValueError, KeyError, IndexError, TypeError, RuntimeError) as exc:
                errors += 1
                record = dict(task_id=task.task_id, family=task.family, profile=task.profile,
                              infra_error=str(exc), trajectory=messages)
            stream.write(json.dumps(record) + "\n")
            stream.flush()

    steps = sum(r.tool_calls_used for r in results)
    schema_errs = sum(r.schema_errors for r in results)
    metrics = {
        "model": model,
        "tasks": count,
        "passed": sum(r.tests_pass for r in results),
        "infra_errors": errors,
        "task_pass_rate": sum(r.tests_pass for r in results) / max(count, 1),
        "tool_call_validity_rate": sum(r.valid_tool_calls for r in results) / max(steps, 1),
        "schema_errors": schema_errs,
        "schema_error_rate": schema_errs / max(steps, 1),
        "clean_end_rate": sum(r.ended_cleanly for r in results) / max(len(results), 1),
        "avg_steps": steps / max(len(results), 1),
        "tok/s": tokens / inference if inference else 0.0,
        "estimated_token_responses": estimates,
        "p50_latency_s": statistics.median(latencies) if latencies else None,
        "anti_cheat_rate": sum(r.anti_cheat_triggered for r in results) / max(len(results), 1),
        "reasoning_budget": reasoning_budget,
        "lora_scale": lora_scale,
        "verify_gate": verify_gate,
        "recoverable_denials": recoverable_denials,
        "gate_triggers": sum(r.gate_triggers for r in results),
        "gate_auto_green": sum(r.gate_auto_green for r in results),
        "gate_fail_reentered": sum(r.gate_fail_reentered for r in results),
        "blocked_denials": sum(r.blocked_denials for r in results),
    }
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf8")
    return metrics


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    ap.add_argument("--api-key", default="local")
    ap.add_argument("--tasks", type=Path, default=ROOT / "data/eval_openclaw_v1.jsonl")
    ap.add_argument("--profile", choices=("task", "openclaw", "pi", "pi_full"), default="task",
                    help="Override task profile (useful when evaluating eval_agent_v1.jsonl OOD).")
    ap.add_argument("--output-dir", type=Path, default=ROOT / "eval/results/openclaw")
    ap.add_argument("--native", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--reasoning-budget", type=int, default=0)
    ap.add_argument("--lora-scale", type=float, default=None)
    ap.add_argument("--adapter-id", type=int, default=0)
    ap.add_argument("--tag", type=str, default=None)
    ap.add_argument("--xml-tool-response", action="store_true", default=False,
                    help="Send tool outputs as user <tool_response> blocks (required for Gemma 4 XML tool parity).")
    ap.add_argument("--verify-gate", action="store_true", default=False,
                    help="Run tests when the model stops unverified; red results re-enter within the same budget.")
    ap.add_argument("--recoverable-denials", action="store_true", default=False,
                    help="Return harmless policy denials as tool errors (locked-test tampering stays fatal).")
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

    fields = {"task_id", "description", "files", "family", "profile", "expect_noop"}
    tasks: list[OpenClawTask] = []
    for line in args.tasks.read_text().splitlines():
        if not line.strip():
            continue
        raw = {k: v for k, v in json.loads(line).items() if k in fields}
        if args.profile != "task":
            raw["profile"] = args.profile
        elif "profile" not in raw:
            raw["profile"] = "openclaw"
        tasks.append(OpenClawTask(**raw))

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
            verify_gate=args.verify_gate,
            recoverable_denials=args.recoverable_denials,
        )
    print(json.dumps(metrics, indent=2))
    print(dest)


if __name__ == "__main__":
    main()
