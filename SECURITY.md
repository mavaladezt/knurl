# Security Policy

## Scope and Trust Model

Knurl is a local-only inference and verification tool designed to run on a developer's own machine.

### Security Boundaries Enforced by Default (`knurl up` & Sidekick)

- **Loopback-only networking:** `knurl up` binds exclusively to `127.0.0.1` (default port `8080`, internal `llama-server` on the next free loopback port with a per-launch random `0600` bearer key). `Host` and `Origin` headers are validated on every HTTP request; cross-origin requests receive `403`.
- **Zero telemetry:** Default `knurl up` inference and Sidekick verification make no outbound network requests. Network access occurs only when you explicitly pull weights (`knurl up --pull`, `knurl pull`), run the installer (`install.sh`), or manually point standalone eval/legacy scripts at a custom remote endpoint.
- **Credential isolation on weight downloads:** `HF_TOKEN` is attached only to the configured Hugging Face origin over HTTPS (or an explicit loopback test override) and is stripped automatically across cross-host redirects.
- **Pinned weight integrity:** Official release pulls verify immutable Hugging Face commit revisions and SHA-256 checksums for every base, draft, manifest, and adapter in `cli/releases/v1.json`. Cached official weights and adapters are re-verified against `cli/releases/v1.json` before `knurl up` launches `llama-server`. Partial `.part` downloads resume only when an expected SHA-256 is verified, using exclusive file locks and `O_NOFOLLOW` hard-link/symlink guards.
- **Opt-in Sidekick permissions:**
  - Starting `knurl up` runs standalone `/v1` inference only unless `--root PATH` is explicitly passed or the current directory has a valid `knurl init` MCP registration.
  - `knurl up --root PATH` starts **check-only** unless `--allow-edits` is explicitly passed (or the project has an edit-enabled `knurl init --allow-edits` grant).
  - Check-only MCP clients (`knurl init --client <name>`) advertise only `knurl_check` (read-only). Write access across both `knurl up` and legacy `knurl serve` requires explicit `--allow-edits` plus a per-session `0600` edit token (`X-Knurl-Edit`) and workspace root hash (`X-Knurl-Root`).
  - Candidate repairs run inside a disposable temporary snapshot copy of the project (skipping symlinks); test files, lockfiles, build scripts, and CI configs are refused (`protected_path`); files with inline tests are refused (`inline_tests`); `.env` / private key files are excluded; live commits verify unchanged original bytes before atomic `os.replace`.

### Residual Trust Boundaries

- **Shared / multi-user hosts:** `/v1/chat/completions`, `/v1/models`, and read-only `/v1/check` are unauthenticated on loopback (`127.0.0.1`), and any same-user process that can read `~/.knurl/journal/` can read the session edit token. Do not run `knurl up` on an untrusted multi-user machine, and run untrusted third-party repositories inside a container or VM.
- **Project toolchains & sandboxes:** `knurl_check` and `knurl_repair` execute local build/test tools (`pytest`, `cargo`, `go`, `tsc`, `javac`, `zig`, etc.) inside an offline native sandbox (`sandbox-exec` on macOS, `bwrap` on Linux; fails closed when unavailable). Do not enable Sidekick on repositories whose build scripts you do not trust.
- **Local audit journals:** Sidekick writes JSONL diagnostics and diff records to `~/.knurl/journal/<root-sha256>/` (`0700` dir, `0600` files) and retains them until removed (`rm -rf ~/.knurl/journal`).
- **Installer behavior:** `https://knurl.build/install.sh` clones tag `v0.2.0` by default and adds `~/.local/share/knurl/bin` to your shell profile unless `--no-modify-path` is passed.

## Reporting a Vulnerability

Please report security issues privately via GitHub Security Advisories at `https://github.com/mavaladezt/knurl/security/advisories/new` (private vulnerability reporting is enabled; do not open a public issue for unpatched security bugs). Include reproduction steps, OS/version, and affected files.
