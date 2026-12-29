"""Isolated Go sandbox verifier for Knurl evaluation and training.

Runs candidate fixes for Go compiler, generics, interface, error-handling, and
concurrency/race-detector tasks in a temporary offline Go module (`GOPROXY=off`)
with locked read-only `eval_test.go`, `go test -race -count=1`, `go vet`,
anti-cheat static checks, and minimal sanitized subprocess environment.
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
DEFAULT_GO_REWARDS_CONFIG = REPO_ROOT / "configs" / "go_rewards.yaml"


@dataclass
class GoTask:
    task_id: str
    category: str
    error_code: str
    description: str
    broken_code: str
    test_code: str
    compiler_error: str = ""
    reference_solution: str = ""
    extra_files: dict[str, str] = field(default_factory=dict)
    source: str = "synthetic_controlled"
    license: str = "Apache-2.0"

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GoTask:
        return cls(
            task_id=data["task_id"],
            category=data["category"],
            error_code=data["error_code"],
            description=data.get("description", ""),
            broken_code=data["broken_code"],
            test_code=data["test_code"],
            compiler_error=data.get("compiler_error", ""),
            reference_solution=data.get("reference_solution", ""),
            extra_files=dict(data.get("extra_files", {})),
            source=data.get("source", "synthetic_controlled"),
            license=data.get("license", "Apache-2.0"),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class GoVerificationResult:
    task_id: str
    format_valid: bool = False
    compile_pass: bool = False
    tests_pass: bool = False
    vet_clean: bool = False
    anti_cheat_triggered: bool = False
    anti_cheat_violations: list[str] = field(default_factory=list)
    reward: float = 0.0
    extract_error: str = ""
    check_stderr: str = ""
    test_output: str = ""
    vet_stderr: str = ""
    verify_seconds: float = 0.0
    extracted_code: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_go_rewards_config(config_path: Path | str = DEFAULT_GO_REWARDS_CONFIG) -> dict[str, Any]:
    return load_policy(config_path)


def strip_thinking_blocks(text: str) -> str:
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    if "<think>" in cleaned.lower():
        cleaned = re.split(r"<think>", cleaned, flags=re.IGNORECASE)[0]
    return cleaned.strip()


def strip_go_tokens(code: str, *, strip_comments: bool = True, strip_strings: bool = True) -> str:
    """Lexically strip Go comments and/or interpreted, raw (`...`), and rune literals."""
    out: list[str] = []
    i = 0
    n = len(code)
    in_line_comment = False
    in_block_comment = False
    in_dquote = False
    in_rune = False
    in_raw = False

    while i < n:
        ch = code[i]
        nxt = code[i + 1] if i + 1 < n else ""

        if in_line_comment:
            if ch == "\n":
                in_line_comment = False
                out.append("\n")
            elif not strip_comments:
                out.append(ch)
            i += 1
            continue

        if in_block_comment:
            if ch == "*" and nxt == "/":
                in_block_comment = False
                if not strip_comments:
                    out.append("*/")
                i += 2
            else:
                if ch == "\n":
                    out.append("\n")
                elif not strip_comments:
                    out.append(ch)
                i += 1
            continue

        if in_dquote:
            if ch == "\\" and i + 1 < n:
                out.append("  " if strip_strings else (ch + nxt))
                i += 2
                continue
            if ch == '"':
                in_dquote = False
                out.append(ch)
            else:
                out.append(("\n" if ch == "\n" else " ") if strip_strings else ch)
            i += 1
            continue

        if in_rune:
            if ch == "\\" and i + 1 < n:
                out.append("  " if strip_strings else (ch + nxt))
                i += 2
                continue
            if ch == "'":
                in_rune = False
                out.append(ch)
            else:
                out.append(" " if strip_strings else ch)
            i += 1
            continue

        if in_raw:
            if ch == "`":
                in_raw = False
                out.append(ch)
            else:
                out.append(("\n" if ch == "\n" else " ") if strip_strings else ch)
            i += 1
            continue

        if ch == "/" and nxt == "/":
            in_line_comment = True
            if not strip_comments:
                out.append("//")
            i += 2
            continue

        if ch == "/" and nxt == "*":
            in_block_comment = True
            if not strip_comments:
                out.append("/*")
            i += 2
            continue

        if ch == '"':
            in_dquote = True
            out.append(ch)
            i += 1
            continue

        if ch == "'":
            in_rune = True
            out.append(ch)
            i += 1
            continue

        if ch == "`":
            in_raw = True
            out.append(ch)
            i += 1
            continue

        out.append(ch)
        i += 1

    return "".join(out)


def extract_go_candidate(raw_output: str) -> tuple[str | None, bool, str]:
    """Extract fixed Go source code from model output."""
    if not raw_output or not raw_output.strip():
        return None, False, "empty_output"

    cleaned = strip_thinking_blocks(raw_output)
    if not cleaned:
        return None, False, "empty_after_strip_thinking"

    go_blocks = re.findall(
        r"```(?:golang|go)\s*\n(.*?)```",
        cleaned,
        flags=re.DOTALL | re.IGNORECASE,
    )
    if go_blocks:
        non_empty = [b.strip() for b in go_blocks if b.strip()]
        if non_empty:
            return non_empty[-1] + "\n", True, ""

    generic_blocks = re.findall(r"```\s*\n(.*?)```", cleaned, flags=re.DOTALL)
    if generic_blocks:
        candidate = generic_blocks[-1].strip()
        if candidate and re.search(r"\b(package|func|type|struct|interface|import)\b", candidate):
            return candidate + "\n", True, ""

    return None, False, "no_valid_go_code_block"


def _imports_unsafe_package(no_comments_code: str) -> bool:
    """Detect Go `import "unsafe"` declarations without false-positives on normal string literals."""
    # Single-line import: import "unsafe" or import u "unsafe" or import . `unsafe`
    if re.search(r'(?m)^\s*import\s+(?:(?:[A-Za-z_][A-Za-z0-9_]*|\.)\s+)?["`]unsafe["`]', no_comments_code):
        return True
    # Grouped import block: import ( ... "unsafe" ... )
    for block in re.findall(r'\bimport\s*\((.*?)\)', no_comments_code, flags=re.DOTALL):
        if re.search(r'(?m)^\s*(?:(?:[A-Za-z_][A-Za-z0-9_]*|\.)\s+)?["`]unsafe["`]', block):
            return True
    return False


def check_go_anti_cheat(code: str, config: dict[str, Any]) -> list[str]:
    """Return anti-cheat violation names found in candidate Go code."""
    if not code or not code.strip():
        return ["empty_code"]

    violations: list[str] = []
    anti_cfg = config.get("anti_cheat", {})

    # 1. Check for `import "unsafe"` inside actual import declarations (not arbitrary strings)
    no_comments = strip_go_tokens(code, strip_comments=True, strip_strings=False)
    if _imports_unsafe_package(no_comments):
        violations.append("import_unsafe")

    # 2. Check compiler directives in string-stripped code (before stripping comments)
    no_strings = strip_go_tokens(code, strip_comments=False, strip_strings=True)
    for rule in anti_cfg.get("directive_patterns", []):
        if re.search(rule["pattern"], no_strings):
            violations.append(rule["name"])

    # 3. Check forbidden code patterns in comment- and string-stripped code
    code_only = strip_go_tokens(code, strip_comments=True, strip_strings=True)
    for rule in anti_cfg.get("forbidden_patterns", []):
        if re.search(rule["pattern"], code_only):
            violations.append(rule["name"])

    return violations


def _build_go_env() -> dict[str, str]:
    """Minimal sanitized offline Go environment (never exposes API keys)."""
    allowed = ("PATH", "HOME", "USER", "TMPDIR", "GOPATH", "GOCACHE", "GOMODCACHE", "LANG", "LC_ALL")
    env = {k: os.environ[k] for k in allowed if k in os.environ}
    go_bin = str(Path.home() / ".local" / "go" / "bin")
    local_bin = str(Path.home() / ".local" / "bin")
    parts = [p for p in env.get("PATH", "").split(os.pathsep) if p]
    for extra in (go_bin, local_bin):
        if extra not in parts:
            parts.insert(0, extra)
    env["PATH"] = os.pathsep.join(parts)
    env["GOPROXY"] = "off"
    env["GOSUMDB"] = "off"
    env["CGO_ENABLED"] = "1"
    return env


def _run_go(args: list[str], cwd: Path, env: dict[str, str], timeout_seconds: int) -> tuple[bool, str]:
    try:
        proc = subprocess.run(
            ["go", *args],
            cwd=str(cwd),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
        )
        combined = (proc.stdout or "") + ("\n" if proc.stdout and proc.stderr else "") + (proc.stderr or "")
        return proc.returncode == 0, combined.strip()
    except subprocess.TimeoutExpired:
        return False, f"TIMEOUT after {timeout_seconds}s running go {' '.join(args)}"
    except FileNotFoundError:
        return False, "ERROR: `go` binary not found in PATH"


def _write_go_module(
    mod_dir: Path,
    solution_code: str,
    test_code: str | None,
    extra_files: dict[str, str] | None = None,
) -> Path | None:
    (mod_dir / "go.mod").write_text("module knurltask\n\ngo 1.24\n", encoding="utf-8")

    if extra_files:
        for rel_path, content in extra_files.items():
            clean_rel = Path(rel_path)
            if clean_rel.is_absolute() or ".." in clean_rel.parts:
                raise ValueError(f"Unsafe extra_files path: {rel_path}")
            target = (mod_dir / clean_rel).resolve()
            if not str(target).startswith(str(mod_dir.resolve())):
                raise ValueError(f"Path escape in extra_files: {rel_path}")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")

    (mod_dir / "solution.go").write_text(solution_code, encoding="utf-8")

    test_file: Path | None = None
    if test_code is not None:
        test_file = mod_dir / "eval_test.go"
        test_file.write_text(test_code, encoding="utf-8")
        test_file.chmod(stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)

    return test_file


def capture_go_compiler_or_race_error(
    broken_code: str,
    *,
    test_code: str | None = None,
    extra_files: dict[str, str] | None = None,
    allow_runtime_race_failure: bool = False,
    timeout_seconds: int = 25,
) -> tuple[bool, str]:
    """Run `go test -c` (compile check) and optionally `go test -race` on `broken_code`."""
    env = _build_go_env()
    with tempfile.TemporaryDirectory(prefix="knurl_go_check_") as tmp:
        mod_dir = Path(tmp)
        test_file = _write_go_module(mod_dir, broken_code, test_code, extra_files=extra_files)
        try:
            ok, out = _run_go(["test", "-c", "-o", os.devnull, "./..."], mod_dir, env, timeout_seconds)
            if not ok:
                return False, out
            if allow_runtime_race_failure and test_code is not None:
                t_ok, t_out = _run_go(["test", "-race", "-count=1", "./..."], mod_dir, env, timeout_seconds)
                return t_ok, t_out
            return True, out
        finally:
            if test_file and test_file.exists():
                test_file.chmod(stat.S_IRUSR | stat.S_IWUSR)


def verify_go_candidate(
    task: GoTask,
    raw_model_output: str,
    *,
    rewards_config: dict[str, Any] | None = None,
    run_vet: bool = True,
    is_raw_code: bool = False,
) -> GoVerificationResult:
    """Verify a candidate Go fix for `task` using `go build`, `go test -race`, and `go vet`."""
    t0 = time.perf_counter()
    cfg = rewards_config if rewards_config is not None else load_go_rewards_config()
    weights = cfg["rewards"]
    exec_cfg = cfg.get("execution", {})
    build_timeout = int(exec_cfg.get("build_timeout_seconds", 25))
    test_timeout = int(exec_cfg.get("test_timeout_seconds", 30))
    vet_timeout = int(exec_cfg.get("vet_timeout_seconds", 25))

    result = GoVerificationResult(task_id=task.task_id)

    if is_raw_code:
        code, fmt_ok, err = raw_model_output, bool(raw_model_output.strip()), ""
    else:
        code, fmt_ok, err = extract_go_candidate(raw_model_output)

    result.format_valid = fmt_ok
    result.extract_error = err
    if not fmt_ok or code is None:
        result.reward = 0.0
        result.verify_seconds = round(time.perf_counter() - t0, 3)
        return result

    result.extracted_code = code

    violations = check_go_anti_cheat(code, cfg)
    if violations:
        result.anti_cheat_triggered = True
        result.anti_cheat_violations = violations
        result.reward = float(weights["anti_cheat_penalty"])
        result.verify_seconds = round(time.perf_counter() - t0, 3)
        return result

    reward = float(weights["format_valid"])
    env = _build_go_env()

    with tempfile.TemporaryDirectory(prefix="knurl_go_sandbox_") as tmp:
        mod_dir = Path(tmp)
        test_file = _write_go_module(mod_dir, code, task.test_code, extra_files=task.extra_files)
        try:
            # 1. Compile all packages + tests cleanly
            compile_ok, compile_out = _run_go(["test", "-c", "-o", os.devnull, "./..."], mod_dir, env, build_timeout)
            result.compile_pass = compile_ok
            result.check_stderr = compile_out
            if not compile_ok:
                result.reward = round(reward, 4)
                result.verify_seconds = round(time.perf_counter() - t0, 3)
                return result

            reward += float(weights["compile_pass"])

            # 2. Run locked tests with Go race detector enabled
            test_ok, test_out = _run_go(["test", "-race", "-count=1", "./..."], mod_dir, env, test_timeout)
            result.tests_pass = test_ok
            result.test_output = test_out
            if test_ok:
                reward += float(weights["tests_pass"])

            # 3. go vet cleanliness check
            if run_vet:
                vet_ok, vet_out = _run_go(["vet", "./..."], mod_dir, env, vet_timeout)
                result.vet_clean = vet_ok
                result.vet_stderr = vet_out
                if vet_ok:
                    reward += float(weights["vet_clean"])
        finally:
            if test_file and test_file.exists():
                test_file.chmod(stat.S_IRUSR | stat.S_IWUSR)

    result.reward = round(reward, 4)
    result.verify_seconds = round(time.perf_counter() - t0, 3)
    return result
