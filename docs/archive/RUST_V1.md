# Knurl

**High-accuracy local Rust compiler repair in 4–8 GB offline on your laptop or GPU for $0/token — within ~10 pts of 120B–552B cloud pass@1 via interactive `repair@2` (`81.8%` vs `90.3–92.1%`), or as a `<3s` p50 inference companion (`7B-Q4` on RX 6900 XT, excluding cargo verify) behind a frontier planner.**

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-orange.svg)](../../LICENSE)
[![Website](https://img.shields.io/badge/site-knurl.build-38bdf8.svg)](https://knurl.build)

> **Historical Archive (Dec 2026):** This document preserves the original standalone Rust v1.0 release notes. For the current multi-tier **Knurl v0.2.0 (Nano 9B & Bolt 26B)** release, see the [main README](../../README.md) and [AGENT_AUDIT.md](../../AGENT_AUDIT.md).

**Knurl** brings **Intelligence Density for Code** to consumer hardware: compact, compiler-verified specialist models (`Knurl-Rust-7B-v1` & `Knurl-Rust-14B-v1`, Apache-2.0) paired with a hardened local CLI (`knurl fix`) and native MCP server (`knurl-mcp`) that verify candidate patches against real `cargo check`, optional `--run-tests`, and optional `--run-clippy` inside a disposable workspace before touching your files.

- **Website:** https://knurl.build

---

## Verified 3-Tier Benchmarks

All local runs were measured offline on an **AMD RX 6900 XT (16 GB VRAM)** via `llama-server` (`-ngl 99 -ctk q8_0 -ctv q8_0 --ctx-size 16384`, temperature `0.0` on Turn 1). Reported p50 latencies reflect model inference time (excluding local `cargo` verification time). Cloud open-weight giants were evaluated identically via OpenRouter (`0/195` HTTP errors per model). All Knurl v1.0 runs on `eval_rust_v2`, `repair@2`, and `multifile_v1` achieved **`0.0%` anti-cheat violations** (`unsafe`, `todo!()`, `unimplemented!()`, `#[allow]`, `#[expect]`, and test tampering blocked; `HumanEval-Rust` and the MLX spot-check do not apply the anti-cheat gate).

| Model | Footprint | `eval_rust_v2` `pass@1` (165) | `eval_rust_v2` `repair@2`\* (165) | `multifile_v1` (30, 0-overlap) | `HumanEval-Rust` (156) | Single-File Speed / p50 (MF–v2) |
|---|---|---:|---:|---:|---:|---:|
| *Cloud Open-Weight Giants (API · 80B–744B)* | | | | | | |
| `openai/gpt-oss-120b` | 120B MoE | `92.12%` | — | `100.0%` | — | `136 t/s` / `4.0s` |
| `deepseek/deepseek-v4.1-flash` | 552B MoE | `90.30%` | — | `100.0%` | — | `222 t/s` / `2.0s` |
| `moonshotai/kimi-k2.7-code` | Frontier | `88.48%` | — | `90.00%` | — | `105 t/s` / `5.7s` |
| `z-ai/glm-5.3` | 744B MoE | `76.97%` | — | `83.33%` | — | `130 t/s` / `8.0s` |
| `qwen/qwen3-coder-next` | 80B MoE | `76.36%` | — | `63.33%` | — | `59 t/s` / `3.0s` |
| *Knurl-Rust v1.0 (Local · Apache-2.0 · $0/token)* | | | | | | |
| **`Knurl-Rust-14B-v1-Q4_K_M`** | **8.4 GB** | **`73.33%`** | **`81.82%`** (`5.69s`) | **`76.67%`** | **`76.28%`** | **`46.3 t/s` / `2.6–5.2s`** |
| **`Knurl-Rust-7B-v1-Q8_0`** | **7.6 GB** | **`67.27%`** | **`72.12%`** (`4.29s`) | **`76.67%`** | **`64.74%`** | **`57.8 t/s` / `1.9–3.8s`** |
| **`Knurl-Rust-7B-v1-Q4_K_M`** | **4.4 GB** | **`63.64%`** | **`67.88%`** (`2.85s`) | **`73.33%`** | **`60.90%`** | **`86.0 t/s` / `1.3–2.6s`** |
| *Popular Local Baselines (RX 6900 XT 16 GB)* | | | | | | |
| `gpt-oss-20b-MXFP4` | 12.0 GB | `71.52%` | — | `83.33%` | `92.95%` | `137 t/s` |
| `Devstral-Small-2-24B-IQ4_XS` | 12.0 GB | `70.91%` | — | `56.67%` (`3.3%` AC) | `46.15%` | `33 t/s` / `8.1–7.4s` |
| `Qwen2.5-Coder-14B` *(base)* | 8.4 GB | `69.09%` | — | `63.33%` | `73.08%` | `49 t/s` |
| `Qwen3-Coder-30B-A3B` *(MoE)* | 18.0 GB | `63.64%` | — | `60.00%` | `85.26%` | `20 t/s` / `8.5–13s` |
| `Qwen3-14B` *(no-think)* | 8.4 GB | `56.36%` | — | `40.00%` | — | `49 t/s` |
| `Qwen3-8B` *(no-think)* | 4.7 GB | `50.91%` | — | `26.67%` | — | `80 t/s` |
| `Qwen2.5-Coder-7B` *(base)* | 4.4 GB | `49.09%` | — | `43.33%` | `64.10%` | `89–94 t/s` |

*\*`repair@2` is interactive 2-turn repair with live `cargo check` / `cargo test` diagnostics (`avg_turns=1.27` on 14B, `1.33` on 7B-Q8, `1.36` on 7B-Q4; not independent `pass@2` sampling). On `7B-Q4_K_M`, standalone `pass@1` scored `63.64%`, while the interactive run started at `64.24%` on Turn 1 and recovered `6` additional tasks to reach `67.88%`.*

- **Apple Silicon M4 MLX (`Knurl-Rust-7B-v1-4bit`):** `4.0 GB` disk, `4.51 GB` peak unified GPU RAM, `25.0 tok/s` decode, `245.2 tok/s` prefill, `4.78s` p50, `12/12` (`100.0%`) on the `eval_rust_v1` ownership/borrow spot-check.
- **Unseen Exercism Crates (`real_crate_mined`, 25 tasks):** `Knurl-Rust-14B-v1` scores **`96.0%` `pass@1` → `100.0%` `repair@2`** (`100%` on lifetimes, ownership, and type ergonomics).

---

## Quickstart

### 1. Run the Model Locally (Ollama or `llama.cpp`)
```bash
# Ollama
ollama create knurl-rust-7b -f Modelfile.poppy
ollama create knurl-rust-14b -f Modelfile.steven

# llama.cpp (recommended Q8_0 KV cache)
llama-server -m Knurl-Rust-14B-v1-Q4_K_M.gguf \
  --port 8080 --ctx-size 32768 -ngl 99 -ctk q8_0 -ctv q8_0
```

### 2. Auto-Repair a Local Cargo Crate (`knurl fix`)
Verifies candidate patches inside a disposable temp workspace with an isolated `/tmp` `CARGO_TARGET_DIR` (never poisons your project's `target/` cache), refuses to delete or weaken inline `#[cfg(test)]` modules, and commits atomically with concurrent-edit detection.
```bash
uv sync
uv run python cli/knurl_fix.py /path/to/crate \
  --base-url http://127.0.0.1:8080/v1 \
  --model knurl-rust-14b \
  --run-tests --run-clippy --dry-run
```

### 3. Connect via MCP (Claude Code, Cursor, Codex, Zed)
Exposes `knurl_check_crate`, `knurl_fix_crate`, and `knurl_verify_patch` over MCP stdio with fail-closed `KNURL_ALLOWED_ROOTS` and loopback-only endpoint guards by default.
```json
{
  "mcpServers": {
    "knurl-rust": {
      "command": "uv",
      "args": ["run", "python", "cli/knurl_mcp.py"],
      "env": { "KNURL_ALLOWED_ROOTS": "/path/to/workspaces" }
    }
  }
}
```

### 4. Reproduce the Benchmarks & Unit Tests
```bash
uv run pytest -v

# Single-file Rust v2 (165 tasks)
uv run python eval/run_baseline.py \
  --dataset data/eval_rust_v2.jsonl \
  --model Knurl-Rust-14B-v1-Q4_K_M \
  --endpoint http://127.0.0.1:8080/v1

# Interactive 2-turn repair@2
uv run python eval/run_multiturn_eval.py \
  --dataset data/eval_rust_v2.jsonl \
  --model Knurl-Rust-14B-v1-Q4_K_M \
  --endpoint http://127.0.0.1:8080/v1 --max-turns 2

# 0-overlap Multi-file Cargo Workspaces (30 crates)
uv run python eval/run_multifile_eval.py \
  --dataset data/eval_rust_multifile_v1.jsonl \
  --model Knurl-Rust-14B-v1-Q4_K_M \
  --endpoint http://127.0.0.1:8080/v1
```

---

## Data Hygiene & Security Disclosures

- **Zero proprietary distillation:** Trained exclusively on permissively licensed (Apache-2.0 / MIT) compiler-verified Rust tasks (`5,131` candidate rows in `data/v1_unified_summary.json`; `31` rows exceeding `4096` tokens were dropped without truncation to preserve exact final-turn + EOS supervision -> `5,100` trained rows / `212` family-disjoint val rows, `0` shared families/roots/verbatim rows).
- **Verified leakage audit (`data/v1_unified_summary.json`):** `0` exact task ID / `broken_code` / `test_code` overlaps across `eval_rust_v1` & `eval_rust_v2`, `0/30` multi-file crate & file-level normalized textual skeleton overlaps (`>=6` lines after trimming), and `0/156` HumanEval-Rust prompt overlaps.
- **Security boundary:** `knurl fix` and the benchmark verifiers execute `cargo check`/`cargo test` in local temporary directories with a minimal sanitized environment (host secrets are never passed through). When evaluating untrusted third-party repositories, run inside a container (e.g., Docker) for full OS/kernel isolation.

---

## Roadmap: Modular Multi-Language LoRAs (v2)

Keep **one** 4.4 GB or 8.4 GB base model warm in VRAM and hot-swap `~200 MB` compiler-verified specialist LoRAs in milliseconds via CLI + MCP:
- **Rust** — Free forever, Apache-2.0 *(v1.0 released)*
- **TypeScript (`tsc --strict --noUncheckedIndexedAccess` + `node:test`)** — *In progress*
- **Go (`go build` + `go test -race`)** · **Typed Python (`pyright --strict` + `pytest`)** · **C++ (`clang++` + ASan/UBSan)** · **Knurl-Agent-14B** *(local tool-use/SWE-agent specialist)*

---

## Repository Layout

- `cli/knurl_fix.py` & `cli/knurl_mcp.py` — Hardened local auto-repair CLI and MCP stdio server.
- `verifier/` — Isolated Rust (`rust_sandbox.py`, `multifile_sandbox.py`) and TypeScript (`ts_sandbox.py`, `ts_multifile_sandbox.py`) verifiers with anti-cheat static gates.
- `eval/` — Reproducible benchmark runners (`run_baseline.py`, `run_multiturn_eval.py`, `run_multifile_eval.py`, `run_humaneval_rust.py`, `run_ts_eval.py`, `run_ts_multifile_eval.py`) and tracked v1 release reports (`eval/results/v1_release/`).
- `training/` — Audit-clean dataset builders and unified A100/L4 specialist LoRA trainer (`train_specialist_lora.py`).
- `docs/` — Archived release notes (`archive/RUST_V1.md`).
- `site/` — Static landing page and installer script for `knurl.build`.
