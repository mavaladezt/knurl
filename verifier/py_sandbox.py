"""Verify strict Python tasks. Run untrusted code on an isolated host."""

from __future__ import annotations

import io
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import tokenize
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from verifier.reward_config import load_policy

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PY_REWARDS_CONFIG = REPO_ROOT / "configs" / "py_rewards.yaml"


@dataclass
class PyTask:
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
    def from_dict(cls, data: dict[str, Any]) -> PyTask:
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
class PyVerificationResult:
    task_id: str
    format_valid: bool = False
    compile_pass: bool = False
    tests_pass: bool = False
    lint_clean: bool = False
    anti_cheat_triggered: bool = False
    anti_cheat_violations: list[str] = field(default_factory=list)
    reward: float = 0.0
    extract_error: str = ""
    check_stderr: str = ""
    test_output: str = ""
    lint_stderr: str = ""
    verify_seconds: float = 0.0
    infra_error: str = ""
    extracted_code: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_py_rewards_config(
    config_path: Path | str = DEFAULT_PY_REWARDS_CONFIG,
) -> dict[str, Any]:
    return load_policy(config_path)


def strip_thinking_blocks(text: str) -> str:
    # Only remove reasoning before the answer. Tags inside literals are data.
    while True:
        marker = re.search(r"<think>|```|<<<FILE:", text, re.IGNORECASE)
        if not marker or marker.group().lower() != "<think>":
            return text.strip()
        end = re.search(r"</think>", text[marker.end() :], re.IGNORECASE)
        if not end:
            return text[: marker.start()].strip()
        text = text[marker.end() + end.end() :]


def extract_py_candidate(raw_output: str) -> tuple[str | None, bool, str]:
    if not raw_output.strip():
        return None, False, "empty_output"
    cleaned = strip_thinking_blocks(raw_output)
    if not cleaned:
        return None, False, "empty_after_strip_thinking"
    blocks = re.findall(
        r"^```(python3?|py)?[ \t]*\r?\n(.*?)^```[ \t]*\r?$",
        cleaned,
        re.DOTALL | re.IGNORECASE | re.MULTILINE,
    )
    for tagged in (True, False):
        for tag, body in reversed(blocks):
            if bool(tag) == tagged and body.strip():
                return body.strip("\r\n") + "\n", True, ""
    return None, False, "no_valid_py_code_block"


def check_py_anti_cheat(code: str, config: dict[str, Any]) -> list[str]:
    if not code.strip():
        return ["empty_code"]
    comments: list[str] = []
    tokens: list[str] = []
    try:
        for tok in tokenize.generate_tokens(io.StringIO(code).readline):
            if tok.type == tokenize.COMMENT:
                comments.append(tok.string)
            elif tokenize.tok_name[tok.type].startswith(
                ("STRING", "FSTRING_", "TSTRING_")
            ):
                tokens.append("''")
            else:
                tokens.append(tok.string)
    except (tokenize.TokenError, IndentationError):
        # Keep complete tokens and let mypy diagnose incomplete source.
        pass
    rules = config.get("anti_cheat", {})
    return [
        rule["name"]
        for group, source in (
            ("directive_patterns", "\n".join(comments)),
            ("forbidden_patterns", " ".join(tokens)),
        )
        for rule in rules.get(group, [])
        if re.search(rule["pattern"], source)
    ]


def is_test_file(path: str) -> bool:
    name = Path(path.replace("\\", "/")).name
    return (
        name.startswith("test_") and name.endswith(".py") or name.endswith("_test.py")
    )


def _build_py_env() -> dict[str, str]:
    # Resolving the interpreter symlink would lose the virtualenv's bin directory.
    return {
        "PATH": str(Path(sys.executable).parent)
        + os.pathsep
        + os.environ.get("PATH", os.defpath),
        "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
        "PYTHONUTF8": "1",
    }


def _run_py(args: list[str], cwd: Path, timeout: int) -> tuple[bool, str]:
    env = _build_py_env()
    tool = shutil.which(args[0], path=env["PATH"])
    if not tool:
        raise FileNotFoundError(
            f"{args[0]} binary not found in interpreter directory or PATH"
        )
    try:
        proc = subprocess.run(
            [tool, *args[1:]],
            cwd=cwd,
            env=env,
            timeout=timeout,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
        )
    except subprocess.TimeoutExpired:
        return False, f"TIMEOUT after {timeout}s running {args[0]}"
    return proc.returncode == 0, proc.stdout.strip()


def _verify_sources(
    result: PyVerificationResult,
    sources: dict[str, str],
    tests: dict[str, str],
    cfg: dict[str, Any],
    run_lint: bool,
    *,
    extra_files: dict[str, str] | None = None,
) -> None:
    weights = cfg["rewards"]
    limits = cfg.get("execution", {})
    for path, body in sorted(sources.items()):
        if not body.strip() and Path(path).name == "__init__.py":
            continue
        for violation in check_py_anti_cheat(body, cfg):
            prefix = "" if extra_files is not None else f"{path}:"
            result.anti_cheat_violations.append(prefix + violation)
    if result.anti_cheat_violations:
        result.anti_cheat_triggered = True
        result.reward = float(weights["anti_cheat_penalty"])
        return

    result.reward = float(weights["format_valid"])
    try:
        with tempfile.TemporaryDirectory(prefix="knurl_py_") as tmp:
            root = Path(tmp)
            for group in (sources, extra_files or {}, tests):
                for path, content in group.items():
                    rel = Path(path)
                    if rel.is_absolute() or ".." in rel.parts or (root / rel).exists():
                        raise ValueError(f"Unsafe or conflicting file path: {path}")
                    target = root / rel
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_text(content, encoding="utf-8")
                    if group is not sources:
                        target.chmod(0o444)

            paths = sorted(sources)
            result.compile_pass, result.check_stderr = _run_py(
                [
                    "mypy",
                    "--strict",
                    "--no-error-summary",
                    "--explicit-package-bases",
                    "--",
                    *paths,
                ],
                root,
                int(limits.get("build_timeout_seconds", 25)),
            )
            if not result.compile_pass:
                return
            result.tests_pass, result.test_output = _run_py(
                [
                    "pytest",
                    "-q",
                    "--tb=short",
                    "-o",
                    "pythonpath=.",
                    "--",
                    *sorted(tests),
                ],
                root,
                int(limits.get("test_timeout_seconds", 30)),
            )
            if run_lint:
                result.lint_clean, result.lint_stderr = _run_py(
                    [
                        "ruff",
                        "check",
                        "--select",
                        "E,F,B,UP,I",
                        "--target-version",
                        "py312",
                        "--",
                        *paths,
                    ],
                    root,
                    int(limits.get("lint_timeout_seconds", 25)),
                )
    except OSError as exc:
        result.infra_error = str(exc)
    result.reward = round(
        sum(
            float(weights[key])
            for key in ("format_valid", "compile_pass", "tests_pass", "lint_clean")
            if getattr(result, key)
        ),
        4,
    )


def verify_py_candidate(
    task: PyTask,
    raw_model_output: str,
    *,
    rewards_config: dict[str, Any] | None = None,
    run_lint: bool = True,
    is_raw_code: bool = False,
) -> PyVerificationResult:
    start = time.perf_counter()
    result = PyVerificationResult(task.task_id)
    if is_raw_code:
        code = raw_model_output
        result.format_valid = bool(code.strip())
    else:
        code, result.format_valid, result.extract_error = extract_py_candidate(
            raw_model_output
        )
    if result.format_valid and code:
        result.extracted_code = code
        tests = {p: s for p, s in task.extra_files.items() if is_test_file(p)}
        tests["test_eval.py"] = task.test_code
        extras = {p: s for p, s in task.extra_files.items() if not is_test_file(p)}
        _verify_sources(
            result,
            {"solution.py": code},
            tests,
            rewards_config or load_py_rewards_config(),
            run_lint,
            extra_files=extras,
        )
    result.verify_seconds = round(time.perf_counter() - start, 3)
    return result
