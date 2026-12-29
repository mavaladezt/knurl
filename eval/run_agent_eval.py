"""Run local OpenAI chat completions against held-out agent tasks."""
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
from verifier.agent_sandbox import TOOLS, AgentTask, run_agent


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


def evaluate(client, tasks, model, output, native=False, *, reasoning_budget=None, xml_tool_response=False, tolerant_args=False, api_tools=False,
             auto_finish_on_green=False):
    latencies, results = [], []
    tokens = inference = errors = estimates = count = 0
    output.mkdir(parents=True, exist_ok=True)
    with (output / "trajectories.jsonl").open("x", encoding="utf8") as stream:
        for task in tasks:
            count += 1
            messages = []

            def respond(history):
                nonlocal messages, tokens, inference, estimates
                messages = history
                sent_messages = _to_xml_tool_response(history) if (xml_tool_response and not api_tools) else history
                max_tok = 2048 + (reasoning_budget if reasoning_budget and reasoning_budget > 0 else 0)
                payload = dict(model=model, messages=sent_messages, temperature=0, max_tokens=max_tok)
                if api_tools or not native:
                    payload["tools"] = TOOLS
                if reasoning_budget is not None:
                    payload["reasoning_budget_tokens"] = reasoning_budget
                    payload["chat_template_kwargs"] = {"enable_thinking": reasoning_budget > 0}
                start = time.monotonic()
                response = client.post("chat/completions", json=payload)
                response.raise_for_status()
                data = response.json()
                message = data["choices"][0]["message"]
                usage = (data.get("usage") or {}).get("completion_tokens")
                if usage is None:
                    estimates += 1
                    usage = max(1, len(json.dumps(message)) // 4)
                tokens += int(usage)
                inference += time.monotonic() - start
                return message

            started = time.monotonic()
            try:
                result = run_agent(task, respond, tolerant_args=tolerant_args, api_tools=api_tools,
                                   auto_finish_on_green=auto_finish_on_green)
                latencies.append(time.monotonic() - started)
                results.append(result)
                record = dict(asdict(result), latency_s=latencies[-1])
            except (httpx.HTTPError, OSError, ValueError, KeyError, IndexError, TypeError, RuntimeError) as exc:
                errors += 1
                record = dict(task_id=task.task_id, infra_error=str(exc), trajectory=messages)
            stream.write(json.dumps(record) + "\n")
            stream.flush()
    steps = sum(r.tool_calls_used for r in results)
    metrics = {
        "model": model, "tasks": count, "infra_errors": errors,
        "task_pass_rate": sum(r.tests_pass for r in results) / max(count, 1),
        "tool_call_validity_rate": sum(r.valid_tool_calls for r in results) / max(steps, 1),
        "repaired_tool_calls": sum(getattr(r, "repaired_tool_calls", 0) for r in results),
        "tolerant_args": tolerant_args,
        "api_tools": api_tools,
        "auto_finish_on_green": auto_finish_on_green,
        "avg_steps": steps / max(len(results), 1),
        "tok/s": tokens / inference if inference else 0,
        "estimated_token_responses": estimates,
        "p50_latency_s": statistics.median(latencies) if latencies else None,
        "anti_cheat_rate": sum(r.anti_cheat_triggered for r in results) / max(len(results), 1),
    }
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf8")
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    parser.add_argument("--api-key", default="local")
    parser.add_argument("--tasks", type=Path, default=ROOT / "data/eval_agent_v1.jsonl")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "eval/results/agent")
    parser.add_argument("--native", action="store_true", help="Send schema in prompt only for Qwen/Hermes")
    parser.add_argument("--reasoning-budget", type=int, default=None)
    parser.add_argument("--tag", type=str, default=None)
    parser.add_argument("--xml-tool-response", action="store_true", default=False,
                        help="Send tool outputs as user <tool_response> blocks (required for Gemma 4 XML tool parity).")
    parser.add_argument("--tolerant-args", action="store_true", default=False,
                        help="Normalize top-level recognized tool arguments when 'arguments' is omitted/partial.")
    parser.add_argument("--api-tools", action="store_true", default=False,
                        help="Use server-parsed OpenAI native tools with clean non-XML system prompt & role=tool responses.")
    parser.add_argument("--auto-finish-on-green", action="store_true", default=False,
                        help="End the episode as soon as run_tests passes (no finish call needed).")
    args = parser.parse_args()
    url = urlsplit(args.base_url)
    if (url.scheme not in ("http", "https") or url.hostname not in ("localhost", "127.0.0.1", "::1")
            or url.username is not None or url.query or url.fragment or "\\" in args.base_url):
        parser.error("expected loopback inference URL")
    tasks = [AgentTask(**json.loads(line)) for line in args.tasks.read_text().splitlines() if line.strip()]
    dest = args.output_dir / (args.tag or str(time.time_ns()))
    with httpx.Client(base_url=args.base_url, timeout=120, trust_env=False,
                      headers={"Authorization": f"Bearer {args.api_key}"}) as client:
        print(json.dumps(
            evaluate(client, tasks, args.model, dest, args.native,
                     reasoning_budget=args.reasoning_budget, xml_tool_response=args.xml_tool_response,
                     tolerant_args=args.tolerant_args, api_tools=args.api_tools,
                     auto_finish_on_green=args.auto_finish_on_green),
            indent=2,
        ))
    print(dest)


if __name__ == "__main__":
    main()
