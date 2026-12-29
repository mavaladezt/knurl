"""Verify Java 21 tasks. Run untrusted code on an isolated host."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Self

from verifier.reward_config import load_policy

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_JVM_REWARDS_CONFIG = REPO_ROOT / "configs" / "jvm_rewards.yaml"


@dataclass
class JavaTask:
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
    solution_filename: str = "Solution.java"

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Self:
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
            solution_filename=data.get("solution_filename", cls.solution_filename),
            source=data.get("source", "synthetic_controlled"),
            license=data.get("license", "Apache-2.0"),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class JavaVerificationResult:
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


def load_jvm_rewards_config(
    config_path: Path | str = DEFAULT_JVM_REWARDS_CONFIG,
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


load_java_rewards_config = load_jvm_rewards_config


def _extract_candidate(raw_output: str, lang: str) -> tuple[str | None, bool, str]:
    if not raw_output.strip():
        return None, False, "empty_output"
    cleaned = strip_thinking_blocks(raw_output)
    if not cleaned:
        return None, False, "empty_after_strip_thinking"
    tags = "kotlin|kt" if lang == "kotlin" else lang
    blocks = re.findall(
        rf"^```({tags})?[ \t]*\r?\n(.*?)^```[ \t]*\r?$",
        cleaned,
        re.DOTALL | re.IGNORECASE | re.MULTILINE,
    )
    for tagged in (True, False):
        for tag, body in reversed(blocks):
            if bool(tag) == tagged and body.strip():
                return body.strip("\r\n") + "\n", True, ""
    return None, False, f"no_valid_{lang}_code_block"


def extract_java_candidate(raw_output: str) -> tuple[str | None, bool, str]:
    return _extract_candidate(raw_output, "java")


_JAVA_MASK = re.compile(
    r'//[^\r\n]*|/\*.*?\*/|"""(?:\\.|(?!""").)*"""'
    r'|"(?:\\.|[^"\\\r\n])*"|' + r"'(?:\\.|[^'\\\r\n])*'",
    re.DOTALL,
)


def _violations(source: str, config: dict[str, Any], lang: str) -> list[str]:
    rules = config.get("anti_cheat", {})
    return [
        rule["name"]
        for group in ("forbidden_patterns", f"{lang}_patterns")
        for rule in rules.get(group, [])
        if re.search(rule["pattern"], source)
    ]


def check_java_anti_cheat(code: str, config: dict[str, Any]) -> list[str]:
    if not code.strip():
        return ["empty_code"]
    # Java translates Unicode escapes before recognizing comments and strings.
    code = re.sub(r"\\u+([0-9a-fA-F]{4})", lambda m: chr(int(m[1], 16)), code)
    return _violations(_JAVA_MASK.sub(" ", code), config, "java")


def is_test_file(path: str) -> bool:
    name = Path(path.replace("\\", "/")).stem.lower()
    return name.startswith("test_") or name.endswith(("test", "tests"))


def _build_java_env() -> dict[str, str]:
    local = Path.home() / ".local"
    jdk = local / "jvm/jdk21"
    env = {"PATH": os.pathsep.join((
        str(jdk / "bin"), str(local / "bin"), os.environ.get("PATH", os.defpath)
    ))}
    if jdk.is_dir():
        env["JAVA_HOME"] = str(jdk)
    return env


def _run_jvm(args: list[str], cwd: Path, timeout: int, env: dict[str, str]) -> tuple[bool, str]:
    env["TMPDIR"] = str(cwd)
    if not shutil.which(args[0], path=env["PATH"]):
        raise FileNotFoundError(f"{args[0]} binary not found in PATH")
    try:
        proc = subprocess.run(
            args, cwd=cwd, env=env, timeout=timeout,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, errors="replace",
        )
    except subprocess.TimeoutExpired:
        return False, f"TIMEOUT after {timeout}s running {args[0]}"
    output = proc.stdout.strip()
    if proc.returncode and "Unable to locate a Java Runtime" in output:
        raise OSError(output)
    return proc.returncode == 0, output


def _run_java(args: list[str], cwd: Path, timeout: int) -> tuple[bool, str]:
    return _run_jvm(args, cwd, timeout, _build_java_env())


def _verify_candidate(
    task: JavaTask, raw_output: str, cfg: dict[str, Any], run_strict: bool,
    is_raw_code: bool, *, lang, extract, check, run, commands, result_type,
) -> JavaVerificationResult:
    start = time.perf_counter()
    result = result_type(task.task_id)
    weights = cfg["rewards"]
    limits = cfg.get("execution", {})
    if is_raw_code:
        code = raw_output
        result.format_valid = bool(code.strip())
    else:
        code, result.format_valid, result.extract_error = extract(raw_output)
    try:
        if not result.format_valid or not code:
            return result
        result.extracted_code = code
        result.anti_cheat_violations = check(code, cfg)
        result.anti_cheat_triggered = bool(result.anti_cheat_violations)
        if result.anti_cheat_triggered:
            return result

        with tempfile.TemporaryDirectory(prefix=f"knurl_{lang}_") as tmp:
            root = Path(tmp)
            name = task.solution_filename
            if not isinstance(name, str) or (lang == "java" and not re.fullmatch(r"(?:[^\W\d]|\$)[\w$]*\.java", name)):
                raise ValueError(f"Invalid Java solution filename: {name}")
            if lang == "kotlin" and name != "Solution.kt":
                raise ValueError("Kotlin requires Solution.kt")
            test_name = "EvalTests.java" if lang == "java" else "EvalTests.kt"
            (root / name).write_text(code, encoding="utf-8")
            for path, content in [(test_name, task.test_code), *task.extra_files.items()]:
                rel = Path(path)
                target = root / rel
                if rel.is_absolute() or ".." in rel.parts or target.exists():
                    raise ValueError(f"Unsafe or conflicting file path: {path}")
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(content, encoding="utf-8")
                target.chmod(0o444)

            build, test, strict = commands
            result.compile_pass, result.check_stderr = run(
                build, root, int(limits.get("build_timeout_seconds", 90))
            )
            if result.compile_pass:
                result.tests_pass, result.test_output = run(
                    test, root, int(limits.get("test_timeout_seconds", 60))
                )
                if run_strict:
                    result.strict_clean, result.strict_stderr = run(
                        strict, root, int(limits.get("strict_timeout_seconds", 90))
                    )
    except (OSError, ValueError) as exc:
        result.infra_error = str(exc)
    finally:
        result.verify_seconds = round(time.perf_counter() - start, 3)
        stages = ("format_valid", "compile_pass", "tests_pass", "strict_clean")
        result.reward = (
            float(weights["anti_cheat_penalty"]) if result.anti_cheat_triggered
            else round(sum(float(weights[k]) for k in stages if getattr(result, k)), 4)
        )
    return result


def verify_java_candidate(
    task: JavaTask,
    raw_model_output: str,
    *,
    rewards_config: dict[str, Any] | None = None,
    run_strict: bool = True,
    is_raw_code: bool = False,
) -> JavaVerificationResult:
    sources = [task.solution_filename, "EvalTests.java"]
    return _verify_candidate(
        task, raw_model_output, rewards_config or load_jvm_rewards_config(),
        run_strict, is_raw_code, lang="java", extract=extract_java_candidate,
        check=check_java_anti_cheat, run=_run_java, result_type=JavaVerificationResult,
        commands=(
            ["javac", *sources],
            ["java", "-ea", "EvalTests"],
            ["javac", "-Xlint:all", "-Werror", *sources],
        ),
    )
