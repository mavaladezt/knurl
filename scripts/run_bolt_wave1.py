#!/usr/bin/env python3
"""Run Wave 1 (Stock + Final LoRA @ 1.0 across all 15 Bolt Bits) cleanly on Ubuntu."""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNNER = [sys.executable, str(ROOT / "scripts" / "run_bolt_26b_eval.py")]
SERVER = "http://127.0.0.1:18080"
MODEL = "gemma-4-26B-A4B-it-UD-IQ4_XS"

# (suite, adapter_substr, scale, thinking, tag)
JOBS = [
    # 1. Diff
    ("diff_v2", "", 0.0, "off", "stock_iq4xs_t0"),
    ("diff_v2", "Diff-Gemma4-26B-A4B-lora.gguf", 1.0, "off", "diff_final_s10_t0"),
    # 2. Zig
    ("zig_v1", "", 0.0, "off", "stock_iq4xs_t0"),
    ("zig_v1", "Zig-Gemma4-26B-A4B-lora.gguf", 1.0, "off", "zig_final_s10_t0"),
    # 3. JVM (Java 21)
    ("jvm_java", "", 0.0, "off", "stock_iq4xs_t0"),
    ("jvm_java", "JVM-Gemma4-26B-A4B-lora.gguf", 1.0, "off", "jvm_final_s10_t0"),
    # 4. PR Reviewer
    ("reviewer_v1", "", 0.0, "off", "stock_iq4xs_t0"),
    ("reviewer_v1", "Reviewer-Gemma4-26B-A4B-lora.gguf", 1.0, "off", "reviewer_final_s10_t0"),
    # 5. SQLite
    ("sql_v1", "", 0.0, "off", "stock_iq4xs_t0"),
    ("sql_v1", "SQL-Gemma4-26B-A4B-lora.gguf", 1.0, "off", "sql_final_s10_t0"),
    # 6. Rattle v1
    ("rattle_v1", "", 0.0, "off", "stock_iq4xs_t0"),
    ("rattle_v1", "Rattle-Gemma4-26B-A4B-lora.gguf", 1.0, "off", "rattle_final_s10_t0"),
    # 7. Hermes (ID + OOD, xml_tool_response)
    ("hermes_id", "", 0.0, "off", "stock_iq4xs_t0"),
    ("hermes_id", "Hermes-Gemma4-26B-A4B-lora.gguf", 1.0, "off", "hermes_final_s10_t0"),
    ("hermes_ood", "", 0.0, "off", "stock_iq4xs_t0"),
    ("hermes_ood", "Hermes-Gemma4-26B-A4B-lora.gguf", 1.0, "off", "hermes_final_s10_t0"),
    # 8. OpenClaw (ID + OOD, xml_tool_response)
    ("openclaw_id", "", 0.0, "off", "stock_iq4xs_t0"),
    ("openclaw_id", "OpenClaw-Gemma4-26B-A4B-lora.gguf", 1.0, "off", "openclaw_final_s10_t0"),
    ("openclaw_ood", "", 0.0, "off", "stock_iq4xs_t0"),
    ("openclaw_ood", "OpenClaw-Gemma4-26B-A4B-lora.gguf", 1.0, "off", "openclaw_final_s10_t0"),
    # 9. Agent (xml_tool_response)
    ("agent_v1", "", 0.0, "off", "stock_iq4xs_t0"),
    ("agent_v1", "Agent-Gemma4-26B-A4B-lora.gguf", 1.0, "off", "agent_final_s10_t0"),
    # 10. Rust multifile
    ("rust_mf", "", 0.0, "off", "stock_iq4xs_t0"),
    ("rust_mf", "Rust-Gemma4-26B-A4B-lora.gguf", 1.0, "off", "rust_final_s10_t0"),
    # 11. TypeScript multifile
    ("ts_mf", "", 0.0, "off", "stock_iq4xs_t0"),
    ("ts_mf", "TS-Gemma4-26B-A4B-lora.gguf", 1.0, "off", "ts_final_s10_t0"),
    # 12. Python multifile
    ("py_mf", "", 0.0, "off", "stock_iq4xs_t0"),
    ("py_mf", "Py-Gemma4-26B-A4B-lora.gguf", 1.0, "off", "py_final_s10_t0"),
    # 13. Go multifile
    ("go_mf", "", 0.0, "off", "stock_iq4xs_t0"),
    ("go_mf", "Go-Gemma4-26B-A4B-lora.gguf", 1.0, "off", "go_final_s10_t0"),
    # 14. C++ multifile
    ("cpp_mf", "", 0.0, "off", "stock_iq4xs_t0"),
    ("cpp_mf", "Cpp-Gemma4-26B-A4B-lora.gguf", 1.0, "off", "cpp_final_s10_t0"),
    # 15. TestGen
    ("testgen_v1", "", 0.0, "off", "stock_iq4xs_t0"),
    ("testgen_v1", "TestGen-Gemma4-26B-A4B-lora.gguf", 1.0, "off", "testgen_final_s10_t0"),
]


def main() -> None:
    t_all = time.time()
    summary = []
    for idx, (suite, adapter, scale, thinking, tag) in enumerate(JOBS, 1):
        cmd = [
            *RUNNER,
            "--server", SERVER,
            "--suite", suite,
            "--adapter", adapter,
            "--scale", str(scale),
            "--thinking", thinking,
            "--tag", tag,
            "--model", MODEL,
        ]
        print(f"\n=== [{idx}/{len(JOBS)}] {suite} :: {tag} (scale={scale}) ===", flush=True)
        t0 = time.time()
        rc = subprocess.run(cmd, cwd=str(ROOT)).returncode
        dt = round(time.time() - t0, 1)
        summary.append({"suite": suite, "tag": tag, "rc": rc, "elapsed_s": dt})
        print(f"--- DONE [{idx}/{len(JOBS)}] {suite} :: {tag} rc={rc} ({dt}s) ---", flush=True)
    total = round(time.time() - t_all, 1)
    out = ROOT / "eval" / "results" / "bolt_26b" / "wave1_summary.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"total_s": total, "jobs": summary}, indent=2) + "\n")
    print(f"\nWAVE1_COMPLETE total_s={total} ok={sum(1 for j in summary if j['rc']==0)}/{len(summary)}", flush=True)


if __name__ == "__main__":
    main()
