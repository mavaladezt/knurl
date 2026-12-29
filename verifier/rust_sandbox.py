"""Isolated Rust sandbox verifier for Knurl evaluation and GRPO RL rewards.

Runs candidate fixes for Rust compiler/borrow-checker tasks in a temporary
crate directory with locked integration tests, offline Cargo execution,
anti-cheat static checks, and configurable GRPO reward weights.
"""

from __future__ import annotations

import os
import re
import stat
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from verifier.reward_config import load_policy

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_REWARDS_CONFIG = REPO_ROOT / "configs" / "rust_rewards.yaml"
DEFAULT_TARGET_DIR = REPO_ROOT / "verifier" / "cargo_cache" / "target"


@dataclass
class RustTask:
    task_id: str
    category: str
    error_code: str
    description: str
    cargo_toml: str
    broken_code: str
    test_code: str
    compiler_error: str = ""
    reference_solution: str = ""
    source: str = "synthetic_controlled"
    license: str = "Apache-2.0"

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RustTask:
        return cls(
            task_id=data["task_id"],
            category=data["category"],
            error_code=data["error_code"],
            description=data.get("description", ""),
            cargo_toml=data["cargo_toml"],
            broken_code=data["broken_code"],
            test_code=data["test_code"],
            compiler_error=data.get("compiler_error", ""),
            reference_solution=data.get("reference_solution", ""),
            source=data.get("source", "synthetic_controlled"),
            license=data.get("license", "Apache-2.0"),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class VerificationResult:
    task_id: str
    format_valid: bool = False
    compile_pass: bool = False
    tests_pass: bool = False
    clippy_clean: bool = False
    anti_cheat_triggered: bool = False
    anti_cheat_violations: list[str] = field(default_factory=list)
    reward: float = 0.0
    extract_error: str = ""
    check_stderr: str = ""
    test_output: str = ""
    clippy_stderr: str = ""
    verify_seconds: float = 0.0
    extracted_code: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_rewards_config(config_path: Path | str = DEFAULT_REWARDS_CONFIG) -> dict[str, Any]:
    return load_policy(config_path)


def strip_thinking_blocks(text: str) -> str:
    """Remove <think>...</think> reasoning blocks emitted by thinking models."""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    # Handle truncated unclosed <think> block gracefully
    if "<think>" in cleaned.lower():
        cleaned = re.split(r"<think>", cleaned, flags=re.IGNORECASE)[0]
    return cleaned.strip()


def strip_rust_comments(code: str, *, strip_strings: bool = False) -> str:
    """Strip Rust // and /* */ comments; optionally blank string literal contents too."""
    out: list[str] = []
    i = 0
    n = len(code)
    in_string = False
    in_raw_hashes: int | None = None
    block_depth = 0

    while i < n:
        ch = code[i]
        nxt = code[i + 1] if i + 1 < n else ""

        if block_depth > 0:
            if ch == "/" and nxt == "*":
                block_depth += 1
                i += 2
            elif ch == "*" and nxt == "/":
                block_depth -= 1
                i += 2
            else:
                if ch == "\n":
                    out.append("\n")
                i += 1
            continue

        if in_raw_hashes is not None:
            if ch == '"':
                hashes = 0
                j = i + 1
                while j < n and code[j] == "#" and hashes < in_raw_hashes:
                    hashes += 1
                    j += 1
                if hashes == in_raw_hashes:
                    out.append('"' + ("#" * hashes))
                    i = j
                    in_raw_hashes = None
                    continue
            out.append(("\n" if ch == "\n" else " ") if strip_strings else ch)
            i += 1
            continue

        if in_string:
            if ch == "\\" and i + 1 < n:
                out.append("  " if strip_strings else (ch + nxt))
                i += 2
                continue
            if ch == '"':
                in_string = False
                out.append(ch)
            else:
                out.append(("\n" if ch == "\n" else " ") if strip_strings else ch)
            i += 1
            continue

        # Check raw string start: r#"..."# or r"..."
        if ch == "r" and (nxt == '"' or nxt == "#"):
            j = i + 1
            hashes = 0
            while j < n and code[j] == "#":
                hashes += 1
                j += 1
            if j < n and code[j] == '"':
                out.append(code[i : j + 1])
                in_raw_hashes = hashes
                i = j + 1
                continue

        if ch == '"':
            in_string = True
            out.append(ch)
            i += 1
            continue

        # Line comment
        if ch == "/" and nxt == "/":
            i += 2
            while i < n and code[i] != "\n":
                i += 1
            continue

        # Block comment (Rust supports nested /* /* */ */)
        if ch == "/" and nxt == "*":
            block_depth = 1
            i += 2
            continue

        out.append(ch)
        i += 1

    return "".join(out)


def _apply_unified_diff(original: str, diff_text: str) -> str | None:
    """Apply a unified diff to `original` using system `patch` in a temp dir."""
    with tempfile.TemporaryDirectory(prefix="knurl_patch_") as tmp:
        tmp_path = Path(tmp)
        target_file = tmp_path / "lib.rs"
        patch_file = tmp_path / "fix.patch"
        target_file.write_text(original, encoding="utf-8")
        patch_file.write_text(diff_text, encoding="utf-8")
        try:
            proc = subprocess.run(
                ["patch", "--batch", "--quiet", str(target_file), str(patch_file)],
                capture_output=True,
                text=True,
                timeout=5,
            )
            if proc.returncode == 0:
                return target_file.read_text(encoding="utf-8")
        except (OSError, subprocess.SubprocessError):
            return None
    return None


def extract_candidate_code(raw_output: str, broken_code: str = "") -> tuple[str | None, bool, str]:
    """Extract fixed Rust source code from model output.

    Supports:
    1. Fenced ```rust / ```rs blocks (preferred).
    2. Fenced ```diff blocks (applied against `broken_code`).
    3. Generic ``` blocks containing Rust-like syntax.
    """
    if not raw_output or not raw_output.strip():
        return None, False, "empty_output"

    cleaned = strip_thinking_blocks(raw_output)
    if not cleaned:
        return None, False, "empty_after_strip_thinking"

    # 1. Explicit rust/rs code blocks
    rust_blocks = re.findall(r"```(?:rust|rs)\s*\n(.*?)```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if rust_blocks:
        # Take the last non-empty rust block (models sometimes show broken snippet then fixed)
        non_empty = [b.strip() for b in rust_blocks if b.strip()]
        if non_empty:
            return non_empty[-1] + "\n", True, ""

    # 2. Explicit diff blocks
    diff_blocks = re.findall(r"```(?:diff|patch)\s*\n(.*?)```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if diff_blocks and broken_code:
        patched = _apply_unified_diff(broken_code, diff_blocks[-1])
        if patched is not None and patched.strip():
            return patched, True, ""
        return None, False, "diff_apply_failed"

    # 3. Generic fenced block
    generic_blocks = re.findall(r"```\s*\n(.*?)```", cleaned, flags=re.DOTALL)
    if generic_blocks:
        candidate = generic_blocks[-1].strip()
        if candidate and re.search(r"\b(fn|pub|struct|enum|impl|use|trait|type)\b", candidate):
            return candidate + "\n", True, ""

    return None, False, "no_valid_rust_code_block"


def check_anti_cheat(code: str, config: dict[str, Any]) -> list[str]:
    """Return a list of anti-cheat violation identifiers found in `code`."""
    violations: list[str] = []
    if not code or not code.strip():
        return ["empty_code"]

    stripped = strip_rust_comments(code, strip_strings=True)
    rules = config.get("anti_cheat", {}).get("forbidden_patterns", [])
    for rule in rules:
        name = rule["name"]
        pattern = rule["pattern"]
        if re.search(pattern, stripped):
            violations.append(name)

    return violations


def _build_cargo_env(target_dir: Path, offline: bool = True) -> dict[str, str]:
    """Minimal sanitized environment so host secrets (e.g. API keys) are never exposed to cargo/tests."""
    allowed_keys = ("PATH", "HOME", "USER", "TMPDIR", "CARGO_HOME", "RUSTUP_HOME", "LANG", "LC_ALL")
    env = {k: os.environ[k] for k in allowed_keys if k in os.environ}
    cargo_bin = str(Path.home() / ".cargo" / "bin")
    path_parts = env.get("PATH", "").split(os.pathsep) if env.get("PATH") else []
    if cargo_bin not in path_parts:
        env["PATH"] = cargo_bin + os.pathsep + env.get("PATH", "")
    env["CARGO_TARGET_DIR"] = str(target_dir)
    if offline:
        env["CARGO_NET_OFFLINE"] = "true"
    env["CARGO_TERM_COLOR"] = "never"
    return env


def _write_sandbox_crate(
    crate_dir: Path,
    cargo_toml: str,
    lib_rs: str,
    test_rs: str | None,
    lockfile_path: Path | None = None,
) -> None:
    src_dir = crate_dir / "src"
    src_dir.mkdir(parents=True, exist_ok=True)
    (crate_dir / "Cargo.toml").write_text(cargo_toml, encoding="utf-8")
    if lockfile_path is not None and lockfile_path.exists() and "[dependencies]" in cargo_toml:
        (crate_dir / "Cargo.lock").write_text(lockfile_path.read_text(encoding="utf-8"), encoding="utf-8")
    (src_dir / "lib.rs").write_text(lib_rs, encoding="utf-8")

    if test_rs is not None:
        tests_dir = crate_dir / "tests"
        tests_dir.mkdir(parents=True, exist_ok=True)
        test_file = tests_dir / "eval_tests.rs"
        test_file.write_text(test_rs, encoding="utf-8")
        # Lock test file read-only during verification
        test_file.chmod(stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)


def _run_cargo(
    args: list[str],
    cwd: Path,
    env: dict[str, str],
    timeout_seconds: int,
) -> tuple[bool, str]:
    try:
        proc = subprocess.run(
            ["cargo", *args],
            cwd=str(cwd),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
        )
        combined = (proc.stdout or "") + ("\n" if proc.stdout and proc.stderr else "") + (proc.stderr or "")
        return proc.returncode == 0, combined.strip()
    except subprocess.TimeoutExpired:
        return False, f"TIMEOUT after {timeout_seconds}s running cargo {' '.join(args)}"
    except FileNotFoundError:
        return False, "ERROR: `cargo` binary not found in PATH"


def capture_compiler_error(
    cargo_toml: str,
    broken_code: str,
    target_dir: Path | str = DEFAULT_TARGET_DIR,
    offline: bool = True,
    timeout_seconds: int = 30,
) -> tuple[bool, str]:
    """Run `cargo check` on `broken_code` and return (compiled_ok, diagnostics)."""
    target_path = Path(target_dir).resolve()
    target_path.mkdir(parents=True, exist_ok=True)
    env = _build_cargo_env(target_path, offline=offline)

    lockfile = target_path.parent / "Cargo.lock"
    if not lockfile.exists():
        lockfile = DEFAULT_TARGET_DIR.parent / "Cargo.lock"
    with tempfile.TemporaryDirectory(prefix="knurl_check_") as tmp:
        crate_dir = Path(tmp)
        _write_sandbox_crate(crate_dir, cargo_toml, broken_code, test_rs=None, lockfile_path=lockfile)
        args = ["check"]
        if offline:
            args.append("--offline")
        return _run_cargo(args, cwd=crate_dir, env=env, timeout_seconds=timeout_seconds)


def verify_candidate(
    task: RustTask,
    raw_model_output: str,
    *,
    rewards_config: dict[str, Any] | None = None,
    target_dir: Path | str = DEFAULT_TARGET_DIR,
    run_clippy: bool = True,
    is_raw_code: bool = False,
) -> VerificationResult:
    """Verify a candidate patch for `task` and compute its GRPO reward score.

    If `is_raw_code=True`, `raw_model_output` is treated directly as Rust source
    code (useful for verifying reference solutions without markdown fences).
    """
    t0 = time.perf_counter()
    cfg = rewards_config if rewards_config is not None else load_rewards_config()
    weights = cfg["rewards"]
    exec_cfg = cfg.get("execution", {})
    offline = bool(exec_cfg.get("offline", True))
    check_timeout = int(exec_cfg.get("check_timeout_seconds", 30))
    test_timeout = int(exec_cfg.get("test_timeout_seconds", 30))
    clippy_timeout = int(exec_cfg.get("clippy_timeout_seconds", 30))

    result = VerificationResult(task_id=task.task_id)

    if is_raw_code:
        code, fmt_ok, err = raw_model_output, bool(raw_model_output.strip()), ""
    else:
        code, fmt_ok, err = extract_candidate_code(raw_model_output, broken_code=task.broken_code)

    result.format_valid = fmt_ok
    result.extract_error = err
    if not fmt_ok or code is None:
        result.reward = 0.0
        result.verify_seconds = round(time.perf_counter() - t0, 3)
        return result

    result.extracted_code = code

    # Static anti-cheat gate BEFORE compiling/executing candidate code
    violations = check_anti_cheat(code, cfg)
    if violations:
        result.anti_cheat_triggered = True
        result.anti_cheat_violations = violations
        result.reward = float(weights["anti_cheat_penalty"])
        result.verify_seconds = round(time.perf_counter() - t0, 3)
        return result

    reward = float(weights["format_valid"])
    target_path = Path(target_dir).resolve()
    target_path.mkdir(parents=True, exist_ok=True)
    env = _build_cargo_env(target_path, offline=offline)

    lockfile = target_path.parent / "Cargo.lock"
    if not lockfile.exists():
        lockfile = DEFAULT_TARGET_DIR.parent / "Cargo.lock"
    with tempfile.TemporaryDirectory(prefix="knurl_sandbox_") as tmp:
        crate_dir = Path(tmp)
        _write_sandbox_crate(crate_dir, task.cargo_toml, code, task.test_code, lockfile_path=lockfile)

        # 1. cargo check --lib
        check_args = ["check", "--lib"]
        if offline:
            check_args.append("--offline")
        check_ok, check_out = _run_cargo(check_args, crate_dir, env, check_timeout)
        result.compile_pass = check_ok
        result.check_stderr = check_out
        if not check_ok:
            result.reward = round(reward, 4)
            result.verify_seconds = round(time.perf_counter() - t0, 3)
            return result

        reward += float(weights["compile_pass"])

        # 2. cargo test --test eval_tests (locked original integration tests)
        test_args = ["test", "--test", "eval_tests"]
        if offline:
            test_args.append("--offline")
        test_ok, test_out = _run_cargo(test_args, crate_dir, env, test_timeout)
        result.tests_pass = test_ok
        result.test_output = test_out
        if test_ok:
            reward += float(weights["tests_pass"])

        # 3. cargo clippy --lib -- -D warnings
        if run_clippy:
            clippy_args = ["clippy", "--lib"]
            if offline:
                clippy_args.append("--offline")
            clippy_args.extend(["--", "-D", "warnings"])
            clippy_ok, clippy_out = _run_cargo(clippy_args, crate_dir, env, clippy_timeout)
            result.clippy_clean = clippy_ok
            result.clippy_stderr = clippy_out
            if clippy_ok:
                reward += float(weights["clippy_clean"])

        # Restore write permission on read-only test file so TemporaryDirectory cleans up cleanly
        test_file = crate_dir / "tests" / "eval_tests.rs"
        if test_file.exists():
            test_file.chmod(stat.S_IRUSR | stat.S_IWUSR)

    result.reward = round(reward, 4)
    result.verify_seconds = round(time.perf_counter() - t0, 3)
    return result
