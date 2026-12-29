#!/usr/bin/env python3
"""Final Bolt (Gemma 4 26B-A4B UD-IQ4_XS) forensic certification suite.

Runs on the active RTX 4090 llama-server (--jinja, all 23 Bolt LoRAs loaded):
1. Native --api-tools smoke check verifying Gemma 4 server-parsed tool_calls.
2. Stock Bolt (BASE scale=0) Agent (30), Hermes OOD (30), Hermes ID (40) under --api-tools.
3. Reviewer Stock vs Reviewer Bit (60) with full per-item records + paired W/L.
4. Deterministic BASE -> Diff -> BASE -> Zig -> BASE adapter isolation receipt.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SERVER = "http://127.0.0.1:18080"
MODEL = "gemma-4-26B-A4B-it-UD-IQ4_XS"
OUT = ROOT / "eval/results/forensic_bolt_iq4xs"


def set_lora(match: str | None, scale: float) -> float:
    adapters = json.loads(urllib.request.urlopen(f"{SERVER}/lora-adapters", timeout=15).read())
    if not match or scale <= 0:
        payload = [{"id": a["id"], "scale": 0.0} for a in adapters]
    else:
        hits = [a for a in adapters if match in str(a.get("path", ""))]
        assert len(hits) == 1, f"Expected 1 adapter for {match}, got {hits}"
        tid = hits[0]["id"]
        payload = [{"id": a["id"], "scale": float(scale) if a["id"] == tid else 0.0} for a in adapters]
    t0 = time.monotonic()
    req = urllib.request.Request(
        f"{SERVER}/lora-adapters",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    urllib.request.urlopen(req, timeout=15).read()
    swap_ms = (time.monotonic() - t0) * 1000.0
    after = json.loads(urllib.request.urlopen(f"{SERVER}/lora-adapters", timeout=15).read())
    active = [(a["id"], a["scale"]) for a in after if abs(float(a.get("scale", 0))) > 1e-6]
    print(f"  [lora] match={match or 'BASE'} scale={scale} active={active} api_toggle_ms={swap_ms:.2f}", flush=True)
    return swap_ms


def chat_once(messages: list[dict], *, tools: list[dict] | None = None, max_tokens: int = 256) -> tuple[dict, float]:
    payload: dict = {
        "model": MODEL,
        "messages": messages,
        "temperature": 0,
        "max_tokens": max_tokens,
        "reasoning_budget_tokens": 0,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if tools:
        payload["tools"] = tools
    t0 = time.monotonic()
    req = urllib.request.Request(
        f"{SERVER}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    data = json.loads(urllib.request.urlopen(req, timeout=60).read())
    return data["choices"][0]["message"], time.monotonic() - t0


def run_smoke_api_tools() -> None:
    sys.path.insert(0, str(ROOT))
    from verifier.agent_sandbox import SYSTEM_API, TOOLS

    set_lora(None, 0.0)
    msg, dt = chat_once(
        [
            {"role": "system", "content": SYSTEM_API},
            {"role": "user", "content": "Inspect the project files first to diagnose the failing unit tests."},
        ],
        tools=TOOLS,
        max_tokens=256,
    )
    tcs = msg.get("tool_calls") or []
    print(f"SMOKE_API_TOOLS ({dt:.2f}s): tool_calls={tcs} content={repr(msg.get('content'))[:120]}", flush=True)
    assert tcs and tcs[0].get("function", {}).get("name"), (
        f"Native --api-tools smoke failed: expected parsed tool_calls, got {msg}"
    )


def run_isolation_check() -> dict:
    prompt = [
        {"role": "system", "content": "You are a concise coding assistant. Follow instructions strictly."},
        {
            "role": "user",
            "content": (
                "Fix the off-by-one bug in `def total(xs): return sum(xs[:-1])` in `calc.py` "
                "using a unified search/replace block."
            ),
        },
    ]
    seq = [
        ("base_1", None, 0.0),
        ("diff_1", "Knurl-Diff-Gemma4-26B-A4B-lora.gguf", 1.0),
        ("base_2", None, 0.0),
        ("zig_1", "Knurl-Zig-Gemma4-26B-A4B-lora.gguf", 1.0),
        ("base_3", None, 0.0),
    ]
    outputs: dict[str, dict] = {}
    for name, match, scale in seq:
        toggle_ms = set_lora(match, scale)
        msg, dt = chat_once(prompt, max_tokens=200)
        outputs[name] = {
            "adapter": match or "BASE",
            "scale": scale,
            "api_toggle_ms": round(toggle_ms, 2),
            "latency_s": round(dt, 3),
            "content": msg.get("content") or "",
        }
    base_exact_recovery = (
        outputs["base_1"]["content"] == outputs["base_2"]["content"] == outputs["base_3"]["content"]
    )
    diff_changed = outputs["diff_1"]["content"] != outputs["base_1"]["content"]
    receipt = {
        "model": MODEL,
        "base_exact_recovery": base_exact_recovery,
        "diff_adapter_changed_output": diff_changed,
        "runs": outputs,
    }
    dest = OUT / "isolation_base_bit_base.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(
        f"ISOLATION: base_exact_recovery={base_exact_recovery} diff_changed={diff_changed} saved={dest}",
        flush=True,
    )
    assert base_exact_recovery, "BASE output did not recover byte-for-byte after adapter swap!"
    return receipt


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    run_smoke_api_tools()

    jobs = [
        (
            "agent_stock_api_tools_t0",
            None,
            0.0,
            [
                sys.executable,
                "eval/run_agent_eval.py",
                "--model",
                MODEL,
                "--base-url",
                f"{SERVER}/v1",
                "--tasks",
                "data/eval_agent_v1.jsonl",
                "--output-dir",
                str(OUT / "agent_v1"),
                "--tag",
                "stock_api_tools_t0",
                "--api-tools",
                "--tolerant-args",
                "--reasoning-budget",
                "0",
            ],
        ),
        (
            "hermes_ood_stock_api_tools_t0",
            None,
            0.0,
            [
                sys.executable,
                "eval/run_hermes_eval.py",
                "--model",
                MODEL,
                "--base-url",
                f"{SERVER}/v1",
                "--tasks",
                "data/eval_agent_v1.jsonl",
                "--output-dir",
                str(OUT / "hermes_ood"),
                "--tag",
                "stock_api_tools_t0",
                "--api-tools",
                "--tolerant-args",
                "--reasoning-budget",
                "0",
            ],
        ),
        (
            "hermes_id_stock_api_tools_t0",
            None,
            0.0,
            [
                sys.executable,
                "eval/run_hermes_eval.py",
                "--model",
                MODEL,
                "--base-url",
                f"{SERVER}/v1",
                "--tasks",
                "data/eval_hermes_v1.jsonl",
                "--output-dir",
                str(OUT / "hermes_id"),
                "--tag",
                "stock_api_tools_t0",
                "--api-tools",
                "--tolerant-args",
                "--reasoning-budget",
                "0",
            ],
        ),
        (
            "reviewer_stock_per_item_t0",
            None,
            0.0,
            [
                sys.executable,
                "eval/run_reviewer_eval.py",
                "--model",
                MODEL,
                "--base-url",
                f"{SERVER}/v1",
                "--reasoning-budget",
                "0",
                "--output",
                str(OUT / "reviewer_v1/stock_per_item_t0.json"),
            ],
        ),
        (
            "reviewer_bit_per_item_t0",
            "Knurl-Reviewer-Gemma4-26B-A4B-lora.gguf",
            1.0,
            [
                sys.executable,
                "eval/run_reviewer_eval.py",
                "--model",
                MODEL,
                "--base-url",
                f"{SERVER}/v1",
                "--reasoning-budget",
                "0",
                "--output",
                str(OUT / "reviewer_v1/bit_per_item_t0.json"),
            ],
        ),
    ]

    for idx, (name, match, scale, cmd) in enumerate(jobs, 1):
        print(f"\n=== [BOLT FINAL CERT {idx}/{len(jobs)}] {name} ===", flush=True)
        set_lora(match, scale)
        t0 = time.time()
        rc = subprocess.run(cmd, cwd=ROOT).returncode
        print(f"--- DONE {name} rc={rc} ({time.time() - t0:.1f}s) ---", flush=True)
        if rc != 0:
            raise SystemExit(rc)

    # Paired Reviewer W/L summary
    rs = json.loads((OUT / "reviewer_v1/stock_per_item_t0.json").read_text())
    rb = json.loads((OUT / "reviewer_v1/bit_per_item_t0.json").read_text())
    s_rec = {r["task_id"]: r for r in rs["records"]}
    b_rec = {r["task_id"]: r for r in rb["records"]}
    w = sum(1 for k in s_rec if b_rec[k]["passed"] and not s_rec[k]["passed"])
    l = sum(1 for k in s_rec if s_rec[k]["passed"] and not b_rec[k]["passed"])
    print(
        f"REVIEWER PAIRED (full_pass@1): stock={rs['full_pass@1']*100:.1f}% (FP={rs['fp']}) "
        f"bit={rb['full_pass@1']*100:.1f}% (FP={rb['fp']}) W={w} L={l} net=+{w-l}",
        flush=True,
    )

    run_isolation_check()
    print("BOLT_FINAL_CERT_ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
