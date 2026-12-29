#!/usr/bin/env python3
"""Knurl Bolt (Gemma 4 26B-A4B) evaluation orchestrator.

Switches active LoRA checkpoint/scale via `POST /lora-adapters` (0ms server restart) and
verifies active state via `GET /lora-adapters` before invoking the exact Knurl eval harnesses.
Automatically enables `--xml-tool-response` for Gemma 4 XML agent suites (hermes/openclaw/agent).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS_ROOT = ROOT / "eval" / "results" / "bolt_26b"


def http_json(url: str, payload: object | None = None, timeout: float = 15.0) -> object:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"} if data is not None else {},
        method="POST" if data is not None else "GET",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = resp.read().decode("utf-8", "replace").strip()
        return json.loads(body) if body else {}


def list_adapters(server_root: str) -> list[dict]:
    res = http_json(f"{server_root}/lora-adapters")
    if isinstance(res, list):
        return res
    raise RuntimeError(f"Unexpected /lora-adapters response: {res}")


def set_adapter(server_root: str, adapter_match: str | None, scale: float) -> tuple[int | None, str]:
    adapters = list_adapters(server_root)
    if not adapter_match or scale <= 0.0:
        if adapters:
            payload = [{"id": a["id"], "scale": 0.0} for a in adapters]
            http_json(f"{server_root}/lora-adapters", payload)
            after = list_adapters(server_root)
            assert all(abs(float(a.get("scale", 0.0))) < 1e-6 for a in after), f"Failed zeroing adapters: {after}"
        return None, "stock"

    matches = [a for a in adapters if adapter_match in str(a.get("path", ""))]
    if len(matches) != 1:
        raise RuntimeError(
            f"Expected 1 adapter matching {adapter_match!r}, got {len(matches)}: {[a.get('path') for a in matches]}"
        )
    target_id = int(matches[0]["id"])
    payload = [{"id": a["id"], "scale": float(scale) if int(a["id"]) == target_id else 0.0} for a in adapters]
    http_json(f"{server_root}/lora-adapters", payload)
    after = list_adapters(server_root)
    active = [a for a in after if abs(float(a.get("scale", 0.0))) > 1e-6]
    assert len(active) == 1 and int(active[0]["id"]) == target_id and abs(float(active[0]["scale"]) - scale) < 1e-4, (
        f"Adapter verification failed: wanted id={target_id} scale={scale}, got {active}"
    )
    return target_id, Path(matches[0]["path"]).name


def build_eval_cmd(suite: str, base_url: str, model: str, tag: str, out_dir: Path, thinking: str) -> list[str]:
    py = sys.executable
    disable_think = thinking == "off"
    budget = 0 if thinking == "off" else int(thinking)

    if suite == "rattle_v1":
        cmd = [py, "eval/run_rattle_eval.py", "--dataset", "data/eval_rattle_v1.jsonl",
               "--results-dir", str(out_dir), "--base-url", base_url, "--model", model, "--tag", tag]
        if disable_think:
            cmd.append("--disable-thinking")
        return cmd

    if suite == "rattle_v2":
        cmd = [py, "eval/run_rattle_eval.py", "--dataset", "data/eval_rattle_v2.jsonl",
               "--results-dir", str(out_dir), "--base-url", base_url, "--model", model, "--tag", tag]
        if disable_think:
            cmd.append("--disable-thinking")
        return cmd

    if suite == "sql_v1":
        cmd = [py, "eval/run_sql_eval.py", "--dataset", "data/eval_sql_v1.jsonl",
               "--results-dir", str(out_dir), "--base-url", base_url, "--model", model, "--tag", tag]
        if disable_think:
            cmd.append("--disable-thinking")
        else:
            cmd.extend(["--reasoning-budget", str(budget)])
        return cmd

    if suite == "hermes_id":
        return [py, "eval/run_hermes_eval.py", "--tasks", "data/eval_hermes_v1.jsonl",
                "--output-dir", str(out_dir), "--base-url", base_url, "--model", model,
                "--tag", tag, "--reasoning-budget", str(budget), "--xml-tool-response"]

    if suite == "hermes_ood":
        return [py, "eval/run_hermes_eval.py", "--tasks", "data/eval_agent_v1.jsonl",
                "--output-dir", str(out_dir), "--base-url", base_url, "--model", model,
                "--tag", tag, "--reasoning-budget", str(budget), "--xml-tool-response"]

    if suite == "openclaw_id":
        return [py, "eval/run_openclaw_eval.py", "--tasks", "data/eval_openclaw_v1.jsonl",
                "--profile", "task", "--output-dir", str(out_dir), "--base-url", base_url,
                "--model", model, "--tag", tag, "--reasoning-budget", str(budget), "--xml-tool-response"]

    if suite == "openclaw_ood":
        return [py, "eval/run_openclaw_eval.py", "--tasks", "data/eval_agent_v1.jsonl",
                "--profile", "openclaw", "--output-dir", str(out_dir), "--base-url", base_url,
                "--model", model, "--tag", tag, "--reasoning-budget", str(budget), "--xml-tool-response"]

    if suite == "agent_v1":
        return [py, "eval/run_agent_eval.py", "--tasks", "data/eval_agent_v1.jsonl",
                "--output-dir", str(out_dir), "--base-url", base_url, "--model", model,
                "--native", "--tag", tag, "--reasoning-budget", str(budget), "--xml-tool-response"]

    if suite == "diff_v2":
        return [py, "eval/run_diff_eval.py", "--dataset", "data/eval_diff_v2.jsonl",
                "--base-url", base_url, "--model", model, "--pass1",
                "--max-tokens", "2048", "--reasoning-budget", str(budget),
                "--output", str(out_dir / f"{tag}.json")]

    if suite == "py_mf":
        cmd = [py, "eval/run_py_multifile_eval.py", "--base-url", base_url, "--model", model,
               "--tag", tag, "--results-dir", str(out_dir)]
        if disable_think:
            cmd.append("--disable-thinking")
        return cmd

    if suite == "rust_mf":
        return [py, "eval/run_multifile_eval.py", "--endpoint", base_url, "--model", model,
                "--results-dir", str(out_dir / tag)]

    if suite == "ts_mf":
        cmd = [py, "eval/run_ts_multifile_eval.py", "--base-url", base_url, "--model", model,
               "--tag", tag, "--results-dir", str(out_dir)]
        if disable_think:
            cmd.append("--disable-thinking")
        return cmd

    if suite == "go_mf":
        cmd = [py, "eval/run_go_multifile_eval.py", "--base-url", base_url, "--model", model,
               "--tag", tag, "--results-dir", str(out_dir)]
        if disable_think:
            cmd.append("--disable-thinking")
        return cmd

    if suite == "cpp_mf":
        cmd = [py, "eval/run_cpp_multifile_eval.py", "--base-url", base_url, "--model", model,
               "--tag", tag, "--results-dir", str(out_dir)]
        if disable_think:
            cmd.append("--disable-thinking")
        return cmd

    if suite == "jvm_java":
        cmd = [py, "eval/run_jvm_eval.py", "--lang", "java", "--dataset", "data/eval_java_v1.jsonl",
               "--results-dir", str(out_dir), "--base-url", base_url, "--model", model, "--tag", tag]
        if disable_think:
            cmd.append("--disable-thinking")
        return cmd

    if suite == "zig_v1":
        cmd = [py, "eval/run_zig_eval.py", "--dataset", "data/eval_zig_v1.jsonl",
               "--results-dir", str(out_dir), "--base-url", base_url, "--model", model, "--tag", tag]
        if disable_think:
            cmd.append("--disable-thinking")
        return cmd

    if suite == "reviewer_v1":
        return [py, "eval/run_reviewer_eval.py", "--base-url", base_url, "--model", model,
                "--pass1", "--reasoning-budget", str(budget),
                "--output", str(out_dir / f"{tag}.json")]

    if suite == "testgen_v1":
        return [py, "eval/run_testgen_eval.py", "--dataset", "data/eval_testgen_v1.jsonl",
                "--langs", "python", "rust",
                "--base-url", base_url, "--model", model, "--pass1",
                "--reasoning-budget", str(budget),
                "--output", str(out_dir / f"{tag}.json")]

    if suite in ("canitedit_dev", "canitedit_sealed"):
        split = "dev" if suite.endswith("_dev") else "sealed"
        return [py, "eval/run_canitedit.py", "--parquet", "data/external/canitedit/test.parquet",
                "--split", split, "--base-url", base_url, "--model", model,
                "--tag", tag, "--results-dir", str(out_dir), "--reasoning-budget", str(budget)]

    if suite in ("bird_dev", "bird_sealed", "bird_dev_grounded", "bird_sealed_grounded"):
        split = "dev" if "_dev" in suite else "sealed"
        cmd = [py, "eval/run_bird_minidev.py", "--data-dir", "data/external/bird_mini_dev",
               "--split", split, "--base-url", base_url, "--model", model,
               "--tag", tag, "--results-dir", str(out_dir), "--reasoning-budget", str(budget)]
        if suite.endswith("_grounded"):
            cmd.append("--value-grounding")
        return cmd

    if suite in ("lcb_dev", "lcb_sealed"):
        split = "dev" if suite.endswith("_dev") else "sealed"
        return [py, "eval/run_livecodebench_v6.py", "--jsonl", "data/external/livecodebench/test6.jsonl",
                "--split", split, "--base-url", base_url, "--model", model,
                "--tag", tag, "--results-dir", str(out_dir), "--reasoning-budget", str(budget)]

    raise ValueError(f"Unknown suite: {suite}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default="http://127.0.0.1:18080")
    ap.add_argument("--suite", required=True)
    ap.add_argument("--adapter", default="", help="Substring of LoRA filename, or empty for Stock")
    ap.add_argument("--scale", type=float, default=0.0)
    ap.add_argument("--thinking", default="off", help="'off' or integer reasoning budget")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--model", default="gemma-4-26B-A4B-it-UD-IQ4_XS")
    ap.add_argument("--results-root", type=Path, default=RESULTS_ROOT)
    args = ap.parse_args()

    out_dir = args.results_root / args.suite
    out_dir.mkdir(parents=True, exist_ok=True)

    aid, aname = set_adapter(args.server.rstrip("/"), args.adapter or None, args.scale)
    print(f"[bolt_26b] suite={args.suite} tag={args.tag} adapter={aname} (id={aid}, scale={args.scale}) thinking={args.thinking}", flush=True)

    env = os.environ.copy()
    home = str(Path.home())
    env["PATH"] = f"{home}/.cargo/bin:{home}/.local/bin:/usr/local/go/bin:/usr/local/bin:/usr/bin:/bin:" + env.get("PATH", "")

    cmd = build_eval_cmd(args.suite, f"{args.server.rstrip('/')}/v1", args.model, args.tag, out_dir, args.thinking)
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=str(ROOT), env=env)
    dt = time.time() - t0
    rec = {
        "ts_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "suite": args.suite,
        "tag": args.tag,
        "adapter": aname,
        "scale": args.scale,
        "thinking": args.thinking,
        "rc": proc.returncode,
        "elapsed_s": round(dt, 1),
    }
    args.results_root.mkdir(parents=True, exist_ok=True)
    with (args.results_root / "runs.jsonl").open("a") as f:
        f.write(json.dumps(rec) + "\n")
    sys.exit(proc.returncode)


if __name__ == "__main__":
    main()
