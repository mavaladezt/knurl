"""Isolated TypeScript sandbox verifier for Knurl evaluation and training.

Runs candidate fixes for strict TypeScript compiler/type-system tasks in a
temporary ESM project directory with locked `node:test` integration tests,
offline `tsc` compilation, strict anti-cheat static checks, and minimal
sanitized subprocess environment.

Supports both single-file (`src/solution.ts`) and multi-file (`<<<FILE: path>>>`)
TypeScript tasks.
"""

from __future__ import annotations

import json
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
DEFAULT_TS_REWARDS_CONFIG = REPO_ROOT / "configs" / "ts_rewards.yaml"
DEFAULT_TS_NODE_MODULES = REPO_ROOT / "verifier" / "ts_cache" / "node_modules"

DEFAULT_TSCONFIG: dict[str, Any] = {
    "compilerOptions": {
        "target": "ES2022",
        "module": "NodeNext",
        "moduleResolution": "NodeNext",
        "strict": True,
        "noImplicitAny": True,
        "strictNullChecks": True,
        "strictFunctionTypes": True,
        "strictBindCallApply": True,
        "strictPropertyInitialization": True,
        "noImplicitThis": True,
        "useUnknownInCatchVariables": True,
        "alwaysStrict": True,
        "noUncheckedIndexedAccess": True,
        "noImplicitReturns": True,
        "noFallthroughCasesInSwitch": True,
        "esModuleInterop": True,
        "forceConsistentCasingInFileNames": True,
        "skipLibCheck": True,
        "rootDir": "src",
        "outDir": "dist",
    },
    "include": ["src/**/*.ts"],
}


@dataclass
class TsTask:
    task_id: str
    category: str
    error_code: str
    description: str
    broken_code: str
    test_code: str
    compiler_error: str = ""
    reference_solution: str = ""
    extra_files: dict[str, str] = field(default_factory=dict)
    tsconfig_overrides: dict[str, Any] = field(default_factory=dict)
    source: str = "synthetic_controlled"
    license: str = "Apache-2.0"

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TsTask:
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
            tsconfig_overrides=dict(data.get("tsconfig_overrides", {})),
            source=data.get("source", "synthetic_controlled"),
            license=data.get("license", "Apache-2.0"),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TsVerificationResult:
    task_id: str
    format_valid: bool = False
    compile_pass: bool = False
    tests_pass: bool = False
    strict_clean: bool = False
    anti_cheat_triggered: bool = False
    anti_cheat_violations: list[str] = field(default_factory=list)
    reward: float = 0.0
    extract_error: str = ""
    check_stderr: str = ""
    test_output: str = ""
    strict_stderr: str = ""
    verify_seconds: float = 0.0
    extracted_code: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_ts_rewards_config(config_path: Path | str = DEFAULT_TS_REWARDS_CONFIG) -> dict[str, Any]:
    return load_policy(config_path)


def strip_thinking_blocks(text: str) -> str:
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    if "<think>" in cleaned.lower():
        cleaned = re.split(r"<think>", cleaned, flags=re.IGNORECASE)[0]
    return cleaned.strip()


def strip_ts_tokens(code: str, *, strip_comments: bool = True, strip_strings: bool = True) -> str:
    """Lexically strip TypeScript comments and/or string/template literal text.

    Preserves code inside `${ ... }` template literal expressions so type cheats
    inside template interpolations (e.g., `${x as any}`) are still detected.
    """
    out: list[str] = []
    i = 0
    n = len(code)
    # Stack of states: ('template', brace_depth) for nested template expressions
    template_brace_stack: list[int] = []
    in_quote: str | None = None  # "'" or '"'
    in_template_text = False
    in_line_comment = False
    in_block_comment = False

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

        if in_quote is not None:
            if ch == "\\" and i + 1 < n:
                out.append("  " if strip_strings else (ch + nxt))
                i += 2
                continue
            if ch == in_quote:
                in_quote = None
                out.append(ch)
            else:
                out.append(("\n" if ch == "\n" else " ") if strip_strings else ch)
            i += 1
            continue

        if in_template_text:
            if ch == "\\" and i + 1 < n:
                out.append("  " if strip_strings else (ch + nxt))
                i += 2
                continue
            if ch == "`":
                in_template_text = False
                out.append("`")
                i += 1
                continue
            if ch == "$" and nxt == "{":
                in_template_text = False
                template_brace_stack.append(1)
                out.append("${")
                i += 2
                continue
            out.append(("\n" if ch == "\n" else " ") if strip_strings else ch)
            i += 1
            continue

        # Normal code state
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

        if ch in ("'", '"'):
            in_quote = ch
            out.append(ch)
            i += 1
            continue

        if ch == "`":
            in_template_text = True
            out.append("`")
            i += 1
            continue

        if template_brace_stack:
            if ch == "{":
                template_brace_stack[-1] += 1
            elif ch == "}":
                template_brace_stack[-1] -= 1
                if template_brace_stack[-1] == 0:
                    template_brace_stack.pop()
                    in_template_text = True

        out.append(ch)
        i += 1

    return "".join(out)


def extract_ts_candidate(raw_output: str) -> tuple[str | None, bool, str]:
    """Extract fixed TypeScript source code from model output."""
    if not raw_output or not raw_output.strip():
        return None, False, "empty_output"

    cleaned = strip_thinking_blocks(raw_output)
    if not cleaned:
        return None, False, "empty_after_strip_thinking"

    ts_blocks = re.findall(
        r"```(?:typescript|ts|tsx)\s*\n(.*?)```",
        cleaned,
        flags=re.DOTALL | re.IGNORECASE,
    )
    if ts_blocks:
        non_empty = [b.strip() for b in ts_blocks if b.strip()]
        if non_empty:
            return non_empty[-1] + "\n", True, ""

    generic_blocks = re.findall(r"```\s*\n(.*?)```", cleaned, flags=re.DOTALL)
    if generic_blocks:
        candidate = generic_blocks[-1].strip()
        if candidate and re.search(
            r"\b(export|function|interface|type|class|const|let|async|import)\b",
            candidate,
        ):
            return candidate + "\n", True, ""

    return None, False, "no_valid_ts_code_block"


def check_ts_anti_cheat(code: str, config: dict[str, Any]) -> list[str]:
    """Return anti-cheat violation names found in candidate TypeScript code."""
    if not code or not code.strip():
        return ["empty_code"]

    violations: list[str] = []
    anti_cfg = config.get("anti_cheat", {})

    # 1. Directive cheats live in comments -> strip strings ONLY first
    no_strings = strip_ts_tokens(code, strip_comments=False, strip_strings=True)
    for rule in anti_cfg.get("directive_patterns", []):
        if re.search(rule["pattern"], no_strings):
            violations.append(rule["name"])

    # 2. Type-bypass & runtime cheats -> strip both comments and strings
    code_only = strip_ts_tokens(code, strip_comments=True, strip_strings=True)
    for rule in anti_cfg.get("forbidden_patterns", []):
        if re.search(rule["pattern"], code_only):
            violations.append(rule["name"])

    return violations


def _build_node_env() -> dict[str, str]:
    """Minimal sanitized env so host secrets (API keys) are never exposed to tsc/node."""
    allowed = ("PATH", "HOME", "USER", "TMPDIR", "LANG", "LC_ALL")
    env = {k: os.environ[k] for k in allowed if k in os.environ}
    local_bin = str(Path.home() / ".local" / "bin")
    local_node_bin = str(Path.home() / ".local" / "node" / "bin")
    parts = [p for p in env.get("PATH", "").split(os.pathsep) if p]
    for extra in (local_node_bin, local_bin):
        if extra not in parts:
            parts.insert(0, extra)
    env["PATH"] = os.pathsep.join(parts)
    env["NODE_NO_WARNINGS"] = "1"
    env["NO_COLOR"] = "1"
    return env


def _run_cmd(cmd: list[str], cwd: Path, env: dict[str, str], timeout_seconds: int) -> tuple[bool, str]:
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
        )
        combined = (proc.stdout or "") + ("\n" if proc.stdout and proc.stderr else "") + (proc.stderr or "")
        return proc.returncode == 0, combined.strip()
    except subprocess.TimeoutExpired:
        return False, f"TIMEOUT after {timeout_seconds}s running {' '.join(cmd)}"
    except FileNotFoundError:
        return False, f"ERROR: `{cmd[0]}` binary not found in PATH"


def _write_ts_project(
    proj_dir: Path,
    solution_code: str,
    test_code: str | None,
    extra_files: dict[str, str] | None = None,
    tsconfig_overrides: dict[str, Any] | None = None,
) -> Path | None:
    src_dir = proj_dir / "src"
    src_dir.mkdir(parents=True, exist_ok=True)

    (proj_dir / "package.json").write_text(
        json.dumps({"name": "knurl-ts-sandbox", "private": True, "type": "module"}, indent=2) + "\n",
        encoding="utf-8",
    )

    tsconfig = json.loads(json.dumps(DEFAULT_TSCONFIG))
    if DEFAULT_TS_NODE_MODULES.exists():
        os.symlink(DEFAULT_TS_NODE_MODULES, proj_dir / "node_modules")
        types_dir = DEFAULT_TS_NODE_MODULES / "@types"
        if types_dir.exists():
            tsconfig["compilerOptions"]["typeRoots"] = [str(types_dir)]
    if tsconfig_overrides:
        tsconfig["compilerOptions"].update(tsconfig_overrides)
    (proj_dir / "tsconfig.json").write_text(json.dumps(tsconfig, indent=2) + "\n", encoding="utf-8")

    # Write any extra helper/interface modules safely inside src/
    if extra_files:
        for rel_path, content in extra_files.items():
            clean_rel = Path(rel_path)
            if clean_rel.is_absolute() or ".." in clean_rel.parts:
                raise ValueError(f"Unsafe extra_files path: {rel_path}")
            target = (src_dir / clean_rel).resolve()
            if not str(target).startswith(str(src_dir.resolve())):
                raise ValueError(f"Path escape in extra_files: {rel_path}")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")

    (src_dir / "solution.ts").write_text(solution_code, encoding="utf-8")

    test_file: Path | None = None
    if test_code is not None:
        test_file = src_dir / "eval_tests.ts"
        test_file.write_text(test_code, encoding="utf-8")
        test_file.chmod(stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)

    return test_file


def capture_ts_compiler_error(
    broken_code: str,
    *,
    test_code: str | None = None,
    extra_files: dict[str, str] | None = None,
    tsconfig_overrides: dict[str, Any] | None = None,
    timeout_seconds: int = 20,
) -> tuple[bool, str]:
    """Run `tsc --noEmit` on `broken_code` and return (compiled_ok, diagnostics)."""
    env = _build_node_env()
    with tempfile.TemporaryDirectory(prefix="knurl_ts_check_") as tmp:
        proj_dir = Path(tmp)
        test_file = _write_ts_project(
            proj_dir,
            broken_code,
            test_code,
            extra_files=extra_files,
            tsconfig_overrides=tsconfig_overrides,
        )
        ok, out = _run_cmd(["tsc", "--noEmit", "--pretty", "false"], proj_dir, env, timeout_seconds)
        if test_file and test_file.exists():
            test_file.chmod(stat.S_IRUSR | stat.S_IWUSR)
        return ok, out


def verify_ts_candidate(
    task: TsTask,
    raw_model_output: str,
    *,
    rewards_config: dict[str, Any] | None = None,
    run_strict_lint: bool = True,
    is_raw_code: bool = False,
) -> TsVerificationResult:
    """Verify a candidate TypeScript patch for `task`."""
    t0 = time.perf_counter()
    cfg = rewards_config if rewards_config is not None else load_ts_rewards_config()
    weights = cfg["rewards"]
    exec_cfg = cfg.get("execution", {})
    typecheck_timeout = int(exec_cfg.get("typecheck_timeout_seconds", 20))
    test_timeout = int(exec_cfg.get("test_timeout_seconds", 20))
    strict_timeout = int(exec_cfg.get("strict_timeout_seconds", 20))

    result = TsVerificationResult(task_id=task.task_id)

    if is_raw_code:
        code, fmt_ok, err = raw_model_output, bool(raw_model_output.strip()), ""
    else:
        code, fmt_ok, err = extract_ts_candidate(raw_model_output)

    result.format_valid = fmt_ok
    result.extract_error = err
    if not fmt_ok or code is None:
        result.reward = 0.0
        result.verify_seconds = round(time.perf_counter() - t0, 3)
        return result

    result.extracted_code = code

    violations = check_ts_anti_cheat(code, cfg)
    if violations:
        result.anti_cheat_triggered = True
        result.anti_cheat_violations = violations
        result.reward = float(weights["anti_cheat_penalty"])
        result.verify_seconds = round(time.perf_counter() - t0, 3)
        return result

    reward = float(weights["format_valid"])
    env = _build_node_env()

    with tempfile.TemporaryDirectory(prefix="knurl_ts_sandbox_") as tmp:
        proj_dir = Path(tmp)
        test_file = _write_ts_project(
            proj_dir,
            code,
            task.test_code,
            extra_files=task.extra_files,
            tsconfig_overrides=task.tsconfig_overrides,
        )
        try:
            # 1. Strict TypeScript compile + emit to dist/
            compile_ok, compile_out = _run_cmd(
                ["tsc", "--project", "tsconfig.json", "--pretty", "false"],
                proj_dir,
                env,
                typecheck_timeout,
            )
            result.compile_pass = compile_ok
            result.check_stderr = compile_out
            if not compile_ok:
                result.reward = round(reward, 4)
                result.verify_seconds = round(time.perf_counter() - t0, 3)
                return result

            reward += float(weights["compile_pass"])

            # 2. Execute locked Node test suite offline
            test_ok, test_out = _run_cmd(
                ["node", "--test", "dist/eval_tests.js"],
                proj_dir,
                env,
                test_timeout,
            )
            result.tests_pass = test_ok
            result.test_output = test_out
            if test_ok:
                reward += float(weights["tests_pass"])

            # 3. Extra strict cleanliness check (noUnusedLocals / noUnusedParameters)
            if run_strict_lint:
                strict_ok, strict_out = _run_cmd(
                    [
                        "tsc",
                        "--project",
                        "tsconfig.json",
                        "--noEmit",
                        "--pretty",
                        "false",
                        "--noUnusedLocals",
                        "--noUnusedParameters",
                    ],
                    proj_dir,
                    env,
                    strict_timeout,
                )
                result.strict_clean = strict_ok
                result.strict_stderr = strict_out
                if strict_ok:
                    reward += float(weights["strict_clean"])
        finally:
            if test_file and test_file.exists():
                test_file.chmod(stat.S_IRUSR | stat.S_IWUSR)

    result.reward = round(reward, 4)
    result.verify_seconds = round(time.perf_counter() - t0, 3)
    return result
