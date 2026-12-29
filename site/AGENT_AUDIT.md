# Knurl — Technical Audit & Evidence Index

**Version:** `0.2.0` · **License:** Apache 2.0 (CLI, verifiers, and Knurl LoRA adapters; upstream base/draft model licenses pinned as Apache-2.0 in [`release.json`](https://knurl.build/release.json) / [`cli/releases/v1.json`](https://github.com/mavaladezt/knurl/blob/main/cli/releases/v1.json); third-party dataset notices in [`NOTICE`](https://github.com/mavaladezt/knurl/blob/main/NOTICE))

Knurl runs one open-weight local coding model in `llama-server` with small task-specialized LoRA adapters behind a single loopback-only gateway (`http://127.0.0.1:8080`). It serves both standalone OpenAI `/v1` coding harnesses and an opt-in, two-tool MCP Sidekick for single-file verified repairs.

---

## 1. Processes, Ports, Platforms, Downloads, and Disk Footprint

| Component | Behavior |
|---|---|
| **Supported platforms** | macOS Apple Silicon (`Darwin-arm64`, 16–24 GB+) and Linux (`x86_64` / `aarch64`, 8–24 GB NVIDIA/AMD GPUs). Intel Macs and native Windows are not yet supported. |
| **Prerequisites** | `llama.cpp` (`llama-server` with `--spec-type`, `--lora-init-without-apply`, `--jinja`, `--alias`), Python 3.11+, `git`, and on Linux `bubblewrap` (`bwrap`) for Sidekick sandboxing (standalone `/v1` does not require `bwrap`). |
| **Gateway (`knurl up`)** | Runs in the foreground on `127.0.0.1:8080` (configurable `--port`). Validates `Host`/`Origin` headers. Zero telemetry or outbound traffic during normal inference. |
| **Inference backend (`llama-server`)** | Spawned on the next free loopback port (e.g. `127.0.0.1:8081`) with a per-launch random `0600` `--api-key-file` (deleted on exit). Single-slot (`-np 1`). |
| **CLI install (`install.sh`)** | Clones tag `v0.2.0` (override with `--version`) into `~/.local/share/knurl/src` (only `knurl`, `cli/`, `verifier/`, `configs/`, `pyproject.toml`), creates `~/.local/share/knurl/src/.venv` (`httpx`, `pyyaml`, `pytest`), writes `~/.local/share/knurl/bin/knurl`, and adds `~/.local/share/knurl/bin` to your shell profile (skip with `--no-modify-path`). Refuses to overwrite directories without `.knurl-managed`. Downloads zero model weights during install. |
| **Weight cache (`knurl up --pull`)** | Downloads SHA-256 verified GGUFs into `~/.knurl/models/<tier>/` from pinned HF commit revisions (`release.json`): **Nano ~6.6 GB (`6.1 GiB`)** total (`5.68 GB` base + `533 MB` / `508 MiB` draft + 7 × `50.3 MB` adapters); **Bolt ~13.9 GB (`12.9 GiB`)** total (`13.60 GB` base + 7 × `37.2 MB` adapters). Re-verified against `cli/releases/v1.json` on launch. |
| **Private journal (Sidekick only)** | Writes `0600` JSONL audit logs and session edit tokens to `~/.knurl/journal/<root-sha256>/`. Delete anytime with `rm -rf ~/.knurl/journal`. |
| **Project files (only on `knurl init`)** | Modifies only the explicitly targeted (`--client`) or detected client MCP config and (only with `--allow-edits`) its guarded rules block (`<!-- knurl:start -->` … `<!-- knurl:end -->`). Note: `.mcp.json` contains machine-specific absolute paths — keep it local (e.g. `.git/info/exclude`). |

---

## 2. Shipping Tiers: Tuned vs. Stock-Routed Packs

Source of truth: [`https://knurl.build/release.json`](https://knurl.build/release.json) (byte-identical to [`cli/releases/v1.json`](https://github.com/mavaladezt/knurl/blob/main/cli/releases/v1.json)).

| Tier | Hardware Target | Memory in Use | Base Model (+ Drafter) | Effective Context | Tuned Adapters (7) | Stock-Routed Packs (base, scale `0.0`) |
|---|---|---|---|---|---|---|
| **Knurl Nano** | `8–12 GB GPUs · 16 GB laptops` | `~6.0–7.05 GiB` | `Qwen3.5-9B-Q4_K_M` + `Qwen3.5-0.8B-Q4_K_M` (`--no-draft` disables) | `8,192` (8 GB) / `16,384` (16 GB) | `diff`, `jvm`, `zig`, `rattle`, `agent`, `hermes`, `openclaw` (`50.3 MB` each) | `cpp`, `go`, `py`, `reviewer`, `rust`, `sql`, `testgen`, `ts` |
| **Knurl Bolt** | `16–24 GB GPUs · 24 GB laptops` | `~13.3–13.85 GiB` | `Gemma 4 26B-A4B-it-UD-IQ4_XS` + zero-RAM `ngram-simple` | `32,768` | `diff`, `zig`, `sql`, `rattle`, `agent`, `hermes`, `openclaw` (`37.2 MB` each) | `cpp`, `go`, `jvm`, `py`, `reviewer`, `rust`, `testgen`, `ts` |

- **Routing & explicit model aliases:** Requests to `knurl-nano` or `knurl-bolt` auto-route per request and report the chosen pack in `X-Knurl-Bit`. Callers or harnesses can deterministically pin any loaded adapter (or stock base) via model alias **`knurl-bolt:<bit>`** / **`knurl-nano:<bit>`** (e.g., `knurl-bolt:openclaw`, `knurl-bolt:hermes`, `knurl-bolt:diff`, `knurl-bolt:zig`, `knurl-bolt:base`) or header `X-Knurl-Bit: <bit>`.
- **Bolt tool-calling protocol:** For OpenAI-compatible clients that send `tools`, use `knurl-bolt` through `knurl up` (auto-routes to `openclaw`, defaults `parallel_tool_calls: false`, and applies Gemma 4 `<tool_response>` formatting in `cli/knurl_router.py:gemma_tool_messages`) or pin `knurl-bolt:openclaw`. Reserve `knurl-bolt:agent` and `knurl-bolt:hermes` for their XML `<tool_call>` prompt formats; loading Bolt adapters directly into raw `llama-server --lora` bypasses the gateway rewrite and will loop on multi-turn tool calls.
- **Stock-routed languages:** Python, TypeScript, Rust, Go, C++, code review, test generation, Nano SQL, and Bolt JVM run the stock base weights (`scale: 0.0`). In Sidekick MCP mode, those repairs return `bit: "base"` (except Bolt >150-line `SEARCH/REPLACE` edits, which apply the `diff` adapter).

---

## 3. Benchmark Receipts & Disclosures

Full machine-readable index: [`https://knurl.build/benchmarks.json`](https://knurl.build/benchmarks.json) (Schema v2, strictly recomputed from all 16 paired per-task receipts in [`receipts/v1/`](https://github.com/mavaladezt/knurl/tree/main/receipts/v1) via `python scripts/update_site_benchmarks.py --validate`).

- **Direct selection & live auto-routing receipts:** All 16 primary benchmark receipts select the target adapter directly and include paired per-task `stock_outcomes` and `knurl_outcomes` plus runnable `rerun` commands targeting `knurl-{tier}:{bit}`. End-to-end default gateway auto-routing (`routing: gateway_auto`, zero manual pins, 270 tasks, 0 infra errors on Ubuntu RX 6900 XT) is verified in [`https://knurl.build/receipts/v1/gateway-auto.json`](https://knurl.build/receipts/v1/gateway-auto.json): Bolt `zig_v1` `92.0%` (`46/50`), Bolt `diff_v2` `70.0%` (`42/60`), Bolt `sql_v1` `71.7%` (`43/60`, vs `81.7%` pinned `knurl-bolt:sql`), Nano `java_v1` `90.0%` (`36/40`), and Nano `diff_v2` `45.0%` (`27/60`).
- **Nano `openclaw` selection note:** `56.7%` (17/30, 0% rule breaks, 0.4% vs 3.6% malformed tool calls) is the best of three tuned variants evaluated on those 30 tasks (`50.0%`, `53.3%`, `56.7%`), tagged `split: "selected-on"`, `selection: "best-of-3"`.
- **Nano `agent` trade-off:** `63.3%` pass (19/30) vs stock `66.7%` (20/30, `--api-tools`), while reducing rule-breaking edits (`13.3% → 3.3%`, 4 vs 1 tasks) and median latency `3.5×` (`17.6 s → 5.06 s`).
- **Task-set reuse disclosure:** `data/eval_agent_v1.jsonl` (30 tasks) is reused across `agent-v1`, `hermes-ood`, and `openclaw-ood` (`split: "heldout_cross_family"` for the cross-harness runs).
- **BIRD SQL split disclosure:** `bolt-bird-sealed` (`32.7%` vs `26.9%` stock, McNemar `p = 0.044`, `n = 260`; stock Qwen3.5-27B scores `33.5%`) is a held-out BIRD Mini-Dev **question** split stratified by `(db_id, difficulty)` — databases are shared with the dev split. External `data/bird_minidev` download is required to rerun.
- **Rattle v2 disclosure:** **Rattle** is an AnTT formal-verification proof DSL used to test tight syntax/tactic compliance (`nano` `56.0%` 84/150, `bolt` `86.0%` 129/150, 1 retry, standardized neutral tactic doc). Nano's standardized run supersedes an earlier Dec 25 `70.7%` pass@1 run on a different prompt. The local Rattle prover binary is not yet packaged publicly.
- **Demo walkthrough disclosure:** The four M4 recordings on [`knurl.build`](https://knurl.build) show where Knurl finished ahead (Bolt on surgical edits, Nano on multi-step debugging). On the mirror pairings over the same two repos (`pallets/itsdangerous`, `vercel/ms`):
  - **Nano surgical edits:** Knurl solved 1 of 2 (missed `ms`), vs stock 2 of 2.
  - **Bolt multi-step debugging:** An earlier Dec 27 raw-server XML run (without `--api-tools` or `knurl up`) solved 1 of 2 (`61.53 s`, `1,544` tokens). In two apples-to-apples reruns through the shipped `knurl up --tier bolt` gateway (`q4_0` KV, `ngram-simple`, OpenAI `tools`, auto-routed to `openclaw`), Bolt solved **2 of 2** both times (`36.87 s` / `526` tokens and `36.93 s` / `414` tokens, `100%` first post-edit check, `13.95 GiB` RSS, `0 MB` swap delta) — matching stock's 2 of 2 while running `1.96×` faster with `67.9%` fewer completion tokens than `knurl-bolt:base` on the exact same gateway (`72.44 s`, `1,289` tokens, `50%` first post-edit check) and `2.02×` faster than the original raw stock run (`q8_0` KV, speculation off, `74.61 s`, `972` tokens). Pinning `knurl-bolt:agent` (an XML-protocol adapter) on an OpenAI `tools` client solved 1 of 2 (`62.37 s`, `857` tokens), and raw `llama-server --lora` without the gateway rewrite looped on multi-turn tool use.
- **Contamination exclusion:** Aider Polyglot was excluded due to Exercism overlap (`23/39` Go, `8/34` Python).
- **Hardware receipts:** Measured decode speed and memory across Apple M5 (24 GB), Apple M4 (24 GB, 0 MB swap), NVIDIA RTX 5070 Ti (16 GB CUDA 12.8, 16K ctx), and AMD RX 6900 XT (16 GB ROCm HIP, 16K ctx) are recorded in [`https://knurl.build/receipts/v1/hardware-speed.json`](https://knurl.build/receipts/v1/hardware-speed.json). 8 GB GPU and 16 GB laptop targets are extrapolated from the measured `~6.0–7.05 GiB` Nano footprint.

---

## 4. What Sidekick Verifiers Actually Prove (and Their Limits)

Sidekick runs checks in a disposable copy of the workspace (skipping symlinks such as `CLAUDE.md -> AGENTS.md`) inside an offline native sandbox (`sandbox-exec` on macOS, `bwrap` on Linux) and returns the exact `check` ID in the JSON receipt:

- **Executable test checks:** `py_unit` (`pytest`), `rust_unit` (`cargo test`), `go_unit` (`go test`) verify behavior covered by the repo's tests.
- **Compile / type / schema checks:** `rust_check`, `rust_metadata`, `go_build`, `go_package`, `ts_project`, `ts_noemit`, `java_compile`, `kotlin_compile`, `zig_ast`, `cpp_syntax`, `rattle_build`, `sql_explain`, `sql_schema`.
- **Syntax-only fallback:** Python projects without tests run `py_compile` — a `PASS` proves valid syntax, not behavioral correctness.
- **Dependency isolation:** `py_unit` uses the project's `.venv/bin/python` when present; missing third-party imports (`ModuleNotFoundError`, `Cannot find module`, unresolved Java classpaths) return `ESCALATE / unavailable` rather than false `failing_check`. Offline sandboxes for Node, Rust, and Go cannot download uncached packages.
- **MCP token budget:** The two-tool schema measures `212` estimated tokens in `knurl doctor --json` (`cli.knurl_mcp.estimate_tokens`, conservative estimator; `~143` tokens under `cl100k_base`) and `~105` tokens per typical receipt.

---

## 5. Known Limits & When to Escalate to a Frontier Model

- **Use Standalone (`/v1`):** Offline or private work, surgical edits, compiler-feedback loops, and tasks matching tuned receipts (Diff, Zig, Java on Nano, SQLite on Bolt, Rattle, tool-use loops).
- **Use Sidekick MCP (`knurl_check` / `knurl_repair`):** One saved source file with a reproducible local build or test failure and a fast deterministic local check.
- **Keep with Frontier Model:** System architecture, multi-file refactors, ambiguous specs, security-critical logic, migrations, wide zero-shot SQL on unfamiliar schemas, long-context repositories exceeding `8K/16K/32K`, or immediately on `ESCALATE`.
- **No unproven cloud-savings guarantee:** Sidekick can offload single-file repair attempts locally; net end-to-end provider token savings across live sessions have not yet been measured in a paired study.
- **Refused files:** Test files, lockfiles, build scripts, and CI/manifest configs return `protected_path`; files containing inline tests return `inline_tests`; `.env`/key/credential files are excluded.
- **Single-slot gateway:** `knurl up` runs 1 KV slot (`-np 1`) to preserve predictable laptop memory footprints.

---

## 6. Verify, Uninstall, and Roll Back

```sh
# 1. Offline hardware, disk, port, sandbox, and llama-server flag check
knurl doctor --json

# 2. Start the gateway in the foreground (pulls weights on first run)
knurl up --pull

# 3. In a second terminal, run the disposable-fixture loopback smoke test
knurl verify --smoke --json

# 4. Validate tracked benchmark receipts against release inventory (from repo checkout)
python scripts/update_site_benchmarks.py --validate

# 5. Remove project MCP integration cleanly
knurl init --client claude --uninstall

# 6. Uninstall CLI, cached weights, journals, and remove the PATH line added by install.sh
rm -rf ~/.local/share/knurl ~/.knurl
# Also remove the `~/.local/share/knurl/bin` PATH line from your shell profile (~/.zshrc, ~/.bashrc, or ~/.profile).
```
