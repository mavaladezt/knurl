"""Verify Kotlin 2.1 tasks. Run untrusted code on an isolated host."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from verifier.java_sandbox import (
    JavaTask,
    JavaVerificationResult,
    _build_java_env,
    _extract_candidate,
    _run_jvm,
    _verify_candidate,
    _violations,
    load_jvm_rewards_config,
)

load_kotlin_rewards_config = load_jvm_rewards_config


@dataclass
class KotlinTask(JavaTask):
    solution_filename: str = "Solution.kt"


class KotlinVerificationResult(JavaVerificationResult):
    pass


def extract_kotlin_candidate(raw_output: str) -> tuple[str | None, bool, str]:
    return _extract_candidate(raw_output, "kotlin")


def _strip_literals(code: str) -> str:
    """Keep executable template expressions, including nested strings and braces."""
    stack = ["code"]
    out = []
    i = 0
    while i < len(code):
        state = stack[-1]
        ch = code[i]
        pair = code[i:i + 2]
        if state == "/*":
            if pair in ("/*", "*/"):
                if pair == "/*":
                    stack.append(pair)
                else:
                    stack.pop()
                i += 2
                continue
        elif state == "//":
            if ch in "\r\n":
                stack.pop()
        elif state in ('"', '"""', "'"):
            if code.startswith(state, i):
                stack.pop()
                i += len(state)
                continue
            if ch == "\\" and state != '"""':
                i += 2
                continue
            if state != "'" and pair == "${":
                stack.append("{")
                out.append(" ")
                i += 2
                continue
        elif pair in ("//", "/*") or ch in ("'", '"'):
            token = pair if ch == "/" else '"""' if code.startswith('"""', i) else ch
            stack.append(token)
            out.append(" ")
            i += len(token)
            continue
        else:
            if state == "{" and ch == "{":
                stack.append("{")
            elif state == "{" and ch == "}":
                stack.pop()
            if ch != "\x60":
                out.append(ch)
        i += 1
    return "".join(out)


def check_kotlin_anti_cheat(code: str, config: dict[str, Any]) -> list[str]:
    if not code.strip():
        return ["empty_code"]
    return _violations(_strip_literals(code), config, "kotlin")


def _build_kotlin_env() -> dict[str, str]:
    env = _build_java_env()
    env["PATH"] = str(Path.home() / ".local/jvm/kotlinc/bin") + os.pathsep + env["PATH"]
    return env


def _run_kotlin(args: list[str], cwd: Path, timeout: int) -> tuple[bool, str]:
    return _run_jvm(args, cwd, timeout, _build_kotlin_env())


def verify_kotlin_candidate(
    task: KotlinTask,
    raw_model_output: str,
    *,
    rewards_config: dict[str, Any] | None = None,
    run_strict: bool = True,
    is_raw_code: bool = False,
) -> KotlinVerificationResult:
    sources = ["Solution.kt", "EvalTests.kt"]
    return _verify_candidate(
        task, raw_model_output, rewards_config or load_jvm_rewards_config(),
        run_strict, is_raw_code, lang="kotlin", extract=extract_kotlin_candidate,
        check=check_kotlin_anti_cheat, run=_run_kotlin, result_type=KotlinVerificationResult,
        commands=(
            ["kotlinc", *sources, "-include-runtime", "-d", "eval.jar"],
            ["java", "-ea", "-jar", "eval.jar"],
            ["kotlinc", "-Werror", *sources, "-d", "strict.jar"],
        ),
    )
