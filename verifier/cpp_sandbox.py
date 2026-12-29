"""Verify C++20 tasks. Run untrusted code on an isolated host."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from verifier.reward_config import load_policy

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CPP_REWARDS_CONFIG = REPO_ROOT / "configs" / "cpp_rewards.yaml"


@dataclass
class CppTask:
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
    def from_dict(cls, data: dict[str, Any]) -> CppTask:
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
class CppVerificationResult:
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
    infra_error: str = ""
    extracted_code: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_cpp_rewards_config(
    config_path: Path | str = DEFAULT_CPP_REWARDS_CONFIG,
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


def extract_cpp_candidate(raw_output: str) -> tuple[str | None, bool, str]:
    if not raw_output.strip():
        return None, False, "empty_output"
    cleaned = strip_thinking_blocks(raw_output)
    if not cleaned:
        return None, False, "empty_after_strip_thinking"
    blocks = re.findall(
        r"^```(cpp|c\+\+|cxx|hpp)?[ \t]*\r?\n(.*?)^```[ \t]*\r?$",
        cleaned,
        re.DOTALL | re.IGNORECASE | re.MULTILINE,
    )
    for tagged in (True, False):
        for tag, body in reversed(blocks):
            if bool(tag) == tagged and body.strip():
                return body.strip("\r\n") + "\n", True, ""
    return None, False, "no_valid_cpp_code_block"


# Consume complete tokens in source order so comment markers inside literals
# and quotes inside comments have no effect. Keep numeric digit separators.
_MASK = re.compile(
    r'//[^\n]*|/\*.*?(?:\*/|\Z)'
    r'|(?:u8|u|U|L)?R"(?P<delimiter>[^\s()\\]{0,16})\(.*?\)(?P=delimiter)"'
    r'|"(?:\\.|[^"\\\n])*"'
    r"|'(?:\\.|[^'\\\n])*'"
    r"|(?P<number>\b[0-9](?:[a-zA-Z0-9_]|'[a-zA-Z0-9_])*)",
    re.DOTALL,
)


def check_cpp_anti_cheat(code: str, config: dict[str, Any]) -> list[str]:
    if not code.strip():
        return ["empty_code"]
    spliced = re.sub(r"\\\r?\n", "", code)
    source = _MASK.sub(lambda m: m.group("number") or " ", spliced)
    rules = config.get("anti_cheat", {})
    return [
        rule["name"]
        for group in ("directive_patterns", "forbidden_patterns")
        for rule in rules.get(group, [])
        if re.search(rule["pattern"], source)
    ]


def is_test_file(path: str) -> bool:
    name = Path(path.replace("\\", "/")).name.lower()
    return name == "eval_tests.cpp" or name.endswith("_test.cpp")


def _build_cpp_env() -> dict[str, str]:
    return {
        "PATH": os.environ.get("PATH", os.defpath),
        "ASAN_OPTIONS": "detect_leaks=1:halt_on_error=1",
        "UBSAN_OPTIONS": "print_stacktrace=1:halt_on_error=1",
    }


def _run_cpp(args: list[str], cwd: Path, timeout: int) -> tuple[bool, str]:
    env = _build_cpp_env()
    env["TMPDIR"] = str(cwd)
    if args[0] == "g++" and not shutil.which("g++", path=env["PATH"]):
        raise FileNotFoundError("g++ binary not found in PATH")
    try:
        proc = subprocess.run(
            args, cwd=cwd, env=env, timeout=timeout,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, errors="replace",
        )
    except subprocess.TimeoutExpired:
        return False, f"TIMEOUT after {timeout}s running {args[0]}"
    output = proc.stdout.strip()
    if proc.returncode and "detect_leaks is not supported" in output:
        raise OSError(output)
    return proc.returncode == 0, output


def _verify_sources(
    result: CppVerificationResult,
    sources: dict[str, str],
    tests: dict[str, str],
    cfg: dict[str, Any],
    run_strict: bool,
    *,
    extra_files: dict[str, str] | None = None,
) -> None:
    weights = cfg["rewards"]
    limits = cfg.get("execution", {})
    for path, body in sorted(sources.items()):
        for violation in check_cpp_anti_cheat(body, cfg):
            prefix = "" if extra_files is not None else f"{path}:"
            result.anti_cheat_violations.append(prefix + violation)
    if result.anti_cheat_violations:
        result.anti_cheat_triggered = True
        result.reward = float(weights["anti_cheat_penalty"])
        return

    result.reward = float(weights["format_valid"])
    try:
        with tempfile.TemporaryDirectory(prefix="knurl_cpp_") as tmp:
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

            # Headers enter through includes, never as precompiled headers.
            root_files = sources.keys() | (extra_files or {}).keys() | tests.keys()
            units = sorted("./" + p for p in root_files if p.endswith(".cpp"))
            flags = [
                "g++", "-std=c++20", "-O1", "-g", "-Wall", "-Wextra",
                "-Wpedantic", "-fsanitize=address,undefined", "-I.",
            ]
            result.compile_pass, result.check_stderr = _run_cpp(
                [*flags, *units, "-o", "runner"],
                root, int(limits.get("build_timeout_seconds", 25)),
            )
            if not result.compile_pass:
                return
            result.tests_pass, result.test_output = _run_cpp(
                ["./runner"], root, int(limits.get("test_timeout_seconds", 30)),
            )
            if run_strict:
                result.strict_clean, result.strict_stderr = _run_cpp(
                    [*flags, "-Werror", "-Wshadow", "-Wconversion", *units,
                     "-o", "strict_runner"],
                    root, int(limits.get("strict_timeout_seconds", 25)),
                )
    except (OSError, ValueError) as exc:
        result.infra_error = str(exc)
    result.reward = round(
        sum(
            float(weights[key])
            for key in ("format_valid", "compile_pass", "tests_pass", "strict_clean")
            if getattr(result, key)
        ),
        4,
    )


def verify_cpp_candidate(
    task: CppTask,
    raw_model_output: str,
    *,
    rewards_config: dict[str, Any] | None = None,
    run_strict: bool = True,
    is_raw_code: bool = False,
) -> CppVerificationResult:
    start = time.perf_counter()
    result = CppVerificationResult(task.task_id)
    if is_raw_code:
        code = raw_model_output
        result.format_valid = bool(code.strip())
    else:
        code, result.format_valid, result.extract_error = extract_cpp_candidate(
            raw_model_output
        )
    if result.format_valid and code:
        result.extracted_code = code
        tests = {p: s for p, s in task.extra_files.items() if is_test_file(p)}
        tests["eval_tests.cpp"] = task.test_code
        extras = {p: s for p, s in task.extra_files.items() if not is_test_file(p)}
        _verify_sources(
            result,
            {"solution.hpp": code},
            tests,
            rewards_config or load_cpp_rewards_config(),
            run_strict,
            extra_files=extras,
        )
    result.verify_seconds = round(time.perf_counter() - start, 3)
    return result
