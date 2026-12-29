# Knurl

**Your laptop’s open models, tuned to code faster and smarter.**

[![Website](https://img.shields.io/badge/site-knurl.build-e84c14.svg)](https://knurl.build)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-orange.svg)](LICENSE)
[![CI](https://github.com/mavaladezt/knurl/actions/workflows/ci.yml/badge.svg)](https://github.com/mavaladezt/knurl/actions/workflows/ci.yml)

Knurl is a free, zero-telemetry local coding server built on `llama.cpp`. It takes open-weight models (**Qwen3.5-9B** and **Gemma 4 26B-A4B**), adds small hot-swappable coding adapters (`37–50 MB` each) and speculative decoding, and serves them from one local endpoint (`http://127.0.0.1:8080/v1`) that plugs straight into your coding agent or editor.

[Live Demo & Website](https://knurl.build) · [Quickstart](#quickstart) · [How It Works](#how-it-works) · [Works With Your Harness](#works-with-your-harness) · [Benchmarks](#benchmarks) · [Technical Audit](AGENT_AUDIT.md)

[![Knurl Bolt vs. Stock Gemma 4 26B-A4B fixing a real pallets/itsdangerous regression on Apple M4](docs/assets/knurl-demo.gif)](https://knurl.build/#demo)

*Recorded on a 24 GB Apple M4 (`2×` playback): Knurl Bolt passes all 297 `itsdangerous` tests in `4.0 s` on the first try vs. `21.9 s` (two attempts) for stock Gemma 4 26B-A4B. [Watch all 4 interactive recordings at knurl.build/#demo →](https://knurl.build/#demo)*

```sh
# 1. Install CLI (macOS Apple Silicon or Linux; requires llama.cpp)
curl -fsSL https://knurl.build/install.sh | sh

# 2. Download verified weights for your machine and start the local server
knurl up --pull
```

- **Use standalone (OpenAI `/v1`):** Point **Pi, OMP, OpenCode, OpenClaw, Hermes, Cline, Roo Code, Aider, Goose, or Zed** at `http://127.0.0.1:8080/v1` (API key `local`) and code offline.
- **Use as a Sidekick (opt-in MCP):** Keep architecture in **Claude Code, Cursor, or Codex**, and offload single-file checks and sandboxed repair loops to your laptop (`knurl init --client claude`).

---

## Why Knurl?

Running raw open models locally often breaks on strict edit formats, multi-step tool loops, or slow token speeds. Knurl fixes those failure modes without requiring a workstation GPU:

- **More tasks solved on the same open weights:** Task-specific adapters snap in on demand for surgical `SEARCH/REPLACE` diffs (`0% → 71.7%` on Bolt; `3.3% → 46.7%` on Nano), multi-step repo repairs (`40% → 80%` on Bolt, `0%` rule-breaking edits), Zig 0.14 (`40% → 92%`), Java (`60% → 90%`), SQLite (`63.3% → 81.7%`), and formal proofs (`41.3% → 86.0%`).
- **Faster edits on consumer hardware:** Up to **110 tok/s** on Apple M5, **80 tok/s** on Apple M4, **440 tok/s** on RTX 5070 Ti, and **238 tok/s** on RX 6900 XT on full-file edits (speculative decoding speeds up edits; new-code generation stays near stock).
- **Cleaner tool use that follows your test rules:** Fewer malformed tool schemas and fewer test-tampering hacks in multi-step agent loops.
- **Private & verifiable by default:** Binds strictly to `127.0.0.1:8080`, verifies every downloaded weight against pinned SHA-256 digests in [`cli/releases/v1.json`](cli/releases/v1.json), and collects zero telemetry.

---

## How It Works

```text
Standalone coding agent / editor        Opt-in MCP Sidekick (Claude Code, Cursor, Codex)
  (Pi, OpenCode, Cline, Aider, Zed...)     │
               │                           ▼
               │                   knurl MCP bridge
               ▼                           │
     ┌─────────────────────────────────────┴──────────────────────────────────────┐
     │                 knurl up  (loopback gateway: 127.0.0.1:8080)               │
     │  • Routes each request to a 37–50 MB coding adapter (or stock base 0.0)    │
     │  • Runs single-slot llama-server with speculative decoding                 │
     │  • Optional offline sandbox verifier (macOS sandbox-exec / Linux bwrap)    │
     └────────────────────────────────────────────────────────────────────────────┘
```

1. **One open model stays warm in RAM:** `Qwen3.5-9B` on Nano (`~6.0–7.05 GiB`) or `Gemma 4 26B-A4B` on Bolt (`~13.3–13.85 GiB`) loads once in single-slot mode (`-np 1`) with predictable memory.
2. **Lightweight coding profiles hot-swap per request:** Seven small adapters (`37–50 MB` each) snap in per request without reloading the base model. Tasks without a tuned adapter (**Python, TypeScript, Rust, Go, C++, code review, test generation**) route cleanly to the stock base model (`scale: 0.0`).
3. **Draft ahead, then optionally verify locally:** On Nano, a `0.8B` drafter speeds up repetitive edits (`--no-draft` disables); on Bolt, zero-RAM `ngram-simple` reuses existing file text. In opt-in Sidekick mode, single-file repairs are checked in an offline sandbox before touching your working tree.

---

## Shipping Tiers

`knurl up --pull` inspects your memory and picks the right tier automatically (or force one with `--tier nano` / `--tier bolt`).

| Tier | Hardware Target | Memory in Use | Download (incl. 7 adapters) | Base Model (+ Drafter) | Context | Tuned Adapters (7) | Stock-Routed (8) |
|---|---|---:|---:|---|---:|---|---|
| **Knurl Nano** | `8–12 GB GPUs · 16 GB laptops`\* | `~6.0–7.05 GiB` | `~6.6 GB` (`6.1 GiB`) | `Qwen3.5-9B-Q4_K_M` + `Qwen3.5-0.8B-Q4_K_M` (`533 MB` / `508 MiB`; `--no-draft` disables) | `8,192` (8 GB) / `16,384` (16 GB) | `diff`, `jvm`, `zig`, `rattle`, `agent`, `hermes`, `openclaw` (`50.3 MB` each) | `cpp`, `go`, `py`, `reviewer`, `rust`, `sql`, `testgen`, `ts` |
| **Knurl Bolt** | `16–24 GB GPUs · 24 GB laptops` | `~13.3–13.85 GiB` | `~13.9 GB` (`12.9 GiB`) | `Gemma 4 26B-A4B-it-UD-IQ4_XS` + zero-RAM `ngram-simple` | `32,768` | `diff`, `zig`, `sql`, `rattle`, `agent`, `hermes`, `openclaw` (`37.2 MB` each) | `cpp`, `go`, `jvm`, `py`, `reviewer`, `rust`, `testgen`, `ts` |

*\*Memory and speed were measured on 24 GB Apple M4/M5 and 16 GB NVIDIA/AMD GPUs; 8–12 GB GPU and 16 GB laptop fit is extrapolated from the measured `~6.0–7.05 GiB` Nano footprint.*

---

## Who Knurl Is For (and Not For)

- **Good fit:** Developers on a **16–24 GB Apple Silicon Mac** or **8–24 GB NVIDIA/AMD Linux GPU** who want a fast, hash-verified, zero-telemetry local coding server via `llama.cpp` — especially for **surgical `SEARCH/REPLACE` diffs, Zig 0.14, Java (Nano), SQLite (Bolt), formal proofs (Rattle/AnTT), and multi-step tool-use loops**.
- **Stock-routed languages (important):** **Python, TypeScript, Rust, Go, C++, code review, and test generation** run the **stock base model (`scale: 0.0`)** on both tiers (no tuned language LoRA — you still get the single warm server and speculative edit speedups).
- **Not a fit yet:** Native Windows, Intel Macs, 8 GB laptops, long-context repositories above `8K`/`16K`/`32K`, or teams expecting frontier-level multi-file architecture.

---

## Quickstart

### Supported Platforms & Prerequisites
- **OS / Arch:** macOS Apple Silicon (`Darwin-arm64`) or Linux (`x86_64` / `aarch64`)
- **`llama.cpp`:** `llama-server` supporting `--spec-type`, `--lora-init-without-apply`, `--jinja`, `--alias`
  - macOS: `brew install llama.cpp`
  - Linux (CUDA / ROCm / Vulkan): build from [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) or install a recent release with GPU support
- **Python 3.11+** and **`git`**
- **Linux Sidekick only:** `bubblewrap` (`sudo apt install bubblewrap` — not required for standalone `/v1` inference)

### 1. Install CLI
```sh
# Convenience installer (pins v0.2.0, adds ~/.local/share/knurl/bin to PATH unless --no-modify-path)
curl -fsSL https://knurl.build/install.sh | sh
export PATH="$HOME/.local/share/knurl/bin:$PATH"   # or open a new terminal

# Or install from source
git clone https://github.com/mavaladezt/knurl.git && cd knurl
pip install -e .        # or: uv sync
```

### 2. Check Hardware, Pull Verified Weights & Start the Gateway
```sh
# 1. Offline hardware, disk, port, sandbox & llama-server flag check
knurl doctor --json

# 2. Download SHA-256 verified weights and start the loopback gateway (runs in foreground)
knurl up --pull

# 3. In a second terminal, verify local wiring on a disposable fixture
knurl verify --smoke --json
```

Useful options:
```sh
knurl up                          # Every run after the first
knurl up --tier bolt              # Force Knurl Bolt (~13.3–13.85 GiB in use)
knurl up --tier nano --no-draft   # Disable Nano's 0.8B speed drafter
knurl status --json               # Live loopback gateway health & loaded adapters
```

---

## Works With Your Harness

### 1. Standalone OpenAI `/v1` Harness
Point Pi / OMP, OpenCode, Cline, Roo Code, Zed, Aider, Goose, Hermes, or OpenClaw at `http://127.0.0.1:8080/v1` with API key `local`:
- **Auto-routed default:** `knurl-nano` or `knurl-bolt` (reports chosen pack in the `X-Knurl-Bit` response header).
- **Explicit adapter pin (deterministic):** `knurl-bolt:<bit>` or `knurl-nano:<bit>` — e.g. `knurl-bolt:hermes`, `knurl-bolt:diff`, `knurl-bolt:zig`, `knurl-bolt:sql`, `knurl-bolt:openclaw`, `knurl-bolt:agent`, `knurl-bolt:base` (or pass header `X-Knurl-Bit: <bit>`).
- **Bolt tool calling:** For OpenAI-compatible clients that send `tools`, use the default `knurl-bolt` model through `knurl up` (auto-routes to `openclaw`, defaults to sequential tool calls, and applies Gemma 4 `<tool_response>` formatting) or pin `knurl-bolt:openclaw`. Reserve `knurl-bolt:agent` and `knurl-bolt:hermes` for their XML `<tool_call>` prompt formats. Do not load Bolt adapters into raw `llama-server --lora` directly for multi-turn tool use without Knurl's gateway rewrite.

### 2. Opt-In Sidekick MCP (Claude Code, Cursor, Codex)
By default, `knurl up` serves standalone `/v1` only. To enable project-scoped local check/repair over MCP stdio:

```sh
# Read-only checks only (exposes knurl_check)
knurl init --client claude

# Opt-in verified single-file repairs (exposes knurl_check + knurl_repair)
knurl init --client claude --allow-edits

# Start the gateway in the same repo (or pass --root PATH; add --allow-edits for write mode)
knurl up --root /path/to/repo --allow-edits
```

**Sidekick boundaries:** Verifiers run in a disposable workspace copy (symlinks skipped) inside an offline native sandbox (`sandbox-exec` on macOS, `bwrap` on Linux) before atomic `os.replace`. Python checks use your project `.venv` when present and return `unavailable` on missing third-party imports (never false `failing_check`); Node/Rust/Go offline sandboxes cannot fetch uncached packages; Python files without tests run `py_compile` (syntax only). Protected test/build/CI files return `protected_path`, inline test files return `inline_tests`, and `.env`/key files are excluded.

---

## Benchmarks

Every row below is backed by paired per-task receipts in [`receipts/v1/`](receipts/v1/) and validated by `python scripts/update_site_benchmarks.py --validate`. Rattle is an AnTT formal-verification DSL (local prover not packaged publicly). Direct-selection `rerun` commands target `knurl-{tier}:{bit}`.

### Knurl Bolt (`Gemma 4 26B-A4B-it-UD-IQ4_XS`)
| Benchmark | Stock Gemma 4 26B-A4B | Knurl Bolt | Change vs. Stock | Notes / Opponents |
|---|---:|---:|---:|---|
| Surgical edits (`diff_v2`, `n=60`) | `0.0%` (`15.0%` repaired headers) | **`71.7%`** (`43/60`, `100%` valid format) | `+56.7 to +71.7 pp` | `Qwen3.5-27B` `0.0%` strict |
| Zig 0.14 systems (`eval_zig_v1`, `n=50`) | `40.0%` (`20/50`) | **`92.0%`** (`46/50`) | `+52.0 pp` | `Qwen2.5-Coder-14B` `78.0%` |
| Formal proofs (`eval_rattle_v2`, `n=150`, 1 retry) | `41.3%` (`62/150`) | **`86.0%`** (`129/150`) | `+44.7 pp` | `100%` on law/loop specs |
| Multi-step repo repair (`eval_agent_v1`, `n=30`) | `40.0%` (`12/30`, `--api-tools`, `10%` broke rules) | **`80.0%`** (`24/30`, `0%` broke rules, `17.7 s` M4) | `+40.0 pp` | M4 24 GB |
| Hermes agent, familiar (`eval_hermes_v1`, `n=40`) | `45.0%` (`18/40`, native tool API) | **`50.0%`** (`20/40`, `2.5%` broke rules) | `+5.0 pp` | |
| Hermes agent, cross-family (`eval_agent_v1`, `n=30`) | `33.3%` (`10/30`, native tool API) | **`60.0%`** (`18/30`, `3.3%` broke rules) | `+26.7 pp` | Shared 30-task suite |
| OpenClaw / Pi, familiar (`eval_openclaw_v1`, `n=40`) | `27.5%` (`11/40`) | **`72.5%`** (`29/40`, `5.0%` broke rules) | `+45.0 pp` | |
| OpenClaw / Pi, cross-family (`eval_agent_v1`, `n=30`) | `50.0%` (`15/30`, `14` schema errors, `37.3 s`) | **`53.3%`** (`16/30`, `1` schema error, `23.1 s`) | `+3.3 pp` (`14×` fewer schema errs, `1.6×` faster) | `Qwen3.5-27B` `73.3%` (`20.0%` broke rules) |
| SQLite (`eval_sql_v1`, `n=60`) | `63.3%` (`38/60`) | **`81.7%`** (`49/60`) | `+18.3 pp` | |
| SQL, held-out BIRD questions (`n=260`) | `26.9%` (`70/260`) | **`32.7%`** (`85/260`, McNemar `p = 0.044`) | `+5.8 pp` | Shared DBs w/ dev split; `Qwen3.5-27B` `33.5%` |

### Knurl Nano (`Qwen3.5-9B-Q4_K_M` + `0.8B` drafter)
| Benchmark | Stock Qwen3.5-9B | Knurl Nano | Change vs. Stock | Notes |
|---|---:|---:|---:|---|
| Surgical edits (`diff_v2`, `n=60`) | `3.3%` (`2/60`) | **`46.7%`** (`28/60`, `100%` apply) | `+43.3 pp` | |
| Java coding (`eval_java_v1`, `n=40`) | `60.0%` (`24/40`, `7.03 s`) | **`90.0%`** (`36/40`, `1.26 s`) | `+30.0 pp` (`5.6×` faster) | |
| Zig 0.14 systems (`eval_zig_v1`, `n=50`, stripped tests) | `72.0%` (`36/50`, `3.56 s`) | **`82.0%`** (`41/50`, `1.01 s`) | `+10.0 pp` (`3.5×` faster) | |
| Multi-step agent, unseen (`eval_agent_v1`, `n=30`)\* | `36.7%` (`11/30`, `10.3%` broke rules, `3.6%` schema errs) | **`56.7%`** (`17/30`, `0.0%` broke rules, `0.4%` schema errs) | `+20.0 pp` | Best of 3 (`50.0%`, `53.3%`, `56.7%`) |
| Rule-breaking edits in repo repair (`eval_agent_v1`, `n=30`) | `13.3%` (`4/30`; `20/30` pass, `--api-tools`, `17.6 s`) | **`3.3%`** (`1/30`; `19/30` pass, `5.06 s`) | `-3.3 pp` pass (`4×` fewer rule breaks, `3.5×` faster) | Small sample (`4` vs `1`) |
| Formal proofs (`eval_rattle_v2`, `n=150`, 1 retry) | `19.3%` (`29/150`) | **`56.0%`** (`84/150`) | `+36.7 pp` | Standardized neutral-doc prompt |

*\*Nano's unseen-agent `56.7%` is the best of three tuned versions evaluated on those 30 tasks (`50.0%`, `53.3%`, `56.7%`).*

### Live Default Gateway Auto-Routing (`receipts/v1/gateway-auto.json`)
Measured end-to-end on Ubuntu RX 6900 XT through default `knurl up --pull` using `--model knurl-bolt` / `--model knurl-nano` with **zero manual adapter pins** (`270` tasks, `0` infra errors):

| Suite (`routing: gateway_auto`) | Stock | Direct Selection | **Default `knurl up` Auto** | Speed / p50 |
|---|---:|---:|---:|---:|
| Bolt `diff_v2` (`n=60`) | `0.0%` (`15%` rep.) | `71.7%` | **`70.0%`** (`42/60`) | `134.0 tok/s` / `3.78 s` |
| Bolt `zig_v1` (`n=50`) | `40.0%` | `92.0%` | **`92.0%`** (`46/50`) | `130.4 tok/s` / `0.53 s` |
| Bolt `sql_v1` (`n=60`) | `63.3%` | `81.7%` | **`71.7%`** (`43/60`)\* | `81.8 tok/s` / `0.69 s` |
| Nano `java_v1` (`n=40`) | `60.0%` | `90.0%` | **`90.0%`** (`36/40`) | `133.1 tok/s` / `0.81 s` |
| Nano `diff_v2` (`n=60`) | `3.3%` | `46.7%` | **`45.0%`** (`27/60`) | `99.0 tok/s` / `6.80 s` |

*\*Strict SQL auto-routing avoids false positives on English prose; pin `knurl-bolt:sql` for the full `81.7%` direct score.*

### Measured Speed & Memory Across 4 Platforms (`receipts/v1/hardware-speed.json`)
*Stock baselines run with speculative decoding off; full-file edits get the largest speedup from speculation, while new-code generation is close to stock.*

| Hardware | Nano (`+ 0.8B draft`) | Bolt (`26B-A4B`) |
|---|---|---|
| **Apple M5 (24 GB)**\* | `21` stock → `27–32` new code · **`85–94 tok/s`** full edits (`6.79–7.05 GiB`) | `33` stock → `32` new code · **`109–110 tok/s`** full edits (`13.40–13.85 GiB`) |
| **Apple M4 (24 GB, 0 MB swap)** | `17` stock → `22–27` new code · **`67–72 tok/s`** full edits (`6.79–7.05 GiB`) | `27` stock → `26–27` new code · **`77–80 tok/s`** full edits (`13.40–13.85 GiB`) |
| **NVIDIA RTX 5070 Ti (16 GB CUDA, 16K ctx)** | `Up to 331 tok/s` full edits (`5.96 GiB` VRAM) | `132` stock → `132` new code · **`440 tok/s`** full edits (`13.31 GiB` VRAM) |
| **AMD RX 6900 XT (16 GB ROCm, 16K ctx)** | `65` stock → `48–58` new code · **`200–201 tok/s`** full edits (`6.08 GiB` VRAM) | `72` stock → `73` new code · **`235–238 tok/s`** full edits (`13.42 GiB` VRAM) |

*\*M5 speeds measured live on a 24 GB M5; unified memory footprints recorded on a dedicated 24 GB M4 with 0 MB swap.*

---

## Repository Layout

| Path | What’s Inside |
|---|---|
| [`cli/`](cli/) | `knurl` CLI, loopback OpenAI `/v1` router/gateway (`knurl_up.py`, `knurl_router.py`), MCP Sidekick (`knurl_mcp.py`), and pinned SHA-256 release manifest (`cli/releases/v1.json`) |
| [`verifier/`](verifier/) | Offline sandboxed compilers, test runners, and reward/repair verifiers (`sandbox-exec` / `bwrap`) |
| [`receipts/v1/`](receipts/v1/) | Paired per-task benchmark receipts (`stock_outcomes` vs. `knurl_outcomes`) with `rerun` commands |
| [`eval/`](eval/) & [`data/`](data/) | Evaluation harnesses and task suites used to reproduce the published receipts |
| [`training/`](training/) & [`notebooks/`](notebooks/) | SFT/RLVR LoRA training scripts, dataset builders, and training notebooks |
| [`configs/`](configs/) | Model tier definitions and verifier reward configs |
| [`site/`](site/) | Source for [knurl.build](https://knurl.build) (`index.html`, `install.sh`, `benchmarks.json`, `llms.txt`) |
| [`tests/`](tests/) & [`scripts/`](scripts/) | Automated test suites and receipt integrity validator (`update_site_benchmarks.py`) |

---

## Technical Audit, Reproducibility & Policies

- **Technical Audit & Evidence Index:** [AGENT_AUDIT.md](AGENT_AUDIT.md) (`https://knurl.build/AGENT_AUDIT.md`)
- **Canonical Release Inventory (pinned revisions & SHA-256):** [cli/releases/v1.json](cli/releases/v1.json)
- **Machine-Readable Benchmarks (Schema v2) & Paired Receipts:** [site/benchmarks.json](site/benchmarks.json) · [receipts/v1/](receipts/v1/)
- **Security Policy & Third-Party Notices:** [SECURITY.md](SECURITY.md) · [NOTICE](NOTICE)
- **Historical Rust v1.0 Archive (Dec 2026):** [docs/archive/RUST_V1.md](docs/archive/RUST_V1.md)

---

## Development, Testing & Uninstall

```sh
# Run the test suite (Rust tests skip automatically if rustc is not installed)
pytest -q

# Validate all 16 paired receipts against cli/releases/v1.json
python scripts/update_site_benchmarks.py --validate

# Uninstall project MCP config, local CLI, weights, and journals
knurl init --client claude --uninstall
rm -rf ~/.local/share/knurl ~/.knurl
# Remove the `~/.local/share/knurl/bin` PATH line from ~/.zshrc, ~/.bashrc, or ~/.profile if added by install.sh
```
