"""Verify Zig 0.14.0 tasks. Run untrusted code on an isolated host."""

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
DEFAULT_ZIG_REWARDS_CONFIG = REPO_ROOT / "configs" / "zig_rewards.yaml"


@dataclass
class ZigTask:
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
    def from_dict(cls, data: dict[str, Any]) -> ZigTask:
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
class ZigVerificationResult:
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
    tests_stripped: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_zig_rewards_config(
    config_path: Path | str = DEFAULT_ZIG_REWARDS_CONFIG,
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


def extract_zig_candidate(raw_output: str) -> tuple[str | None, bool, str]:
    if not raw_output.strip():
        return None, False, "empty_output"
    cleaned = strip_thinking_blocks(raw_output)
    if not cleaned:
        return None, False, "empty_after_strip_thinking"
    blocks = re.findall(
        r"^```(zig)?[ \t]*\r?\n(.*?)^```[ \t]*\r?$",
        cleaned,
        re.DOTALL | re.IGNORECASE | re.MULTILINE,
    )
    for tagged in (True, False):
        for tag, body in reversed(blocks):
            if bool(tag) == tagged and body.strip():
                return body.strip("\r\n") + "\n", True, ""
    return None, False, "no_valid_zig_code_block"


# Zig multiline string lines start with two backslashes. Zig has no block comments.
_MASK = re.compile(
    r'//[^\n]*|\\\\[^\n]*|"(?:\\.|[^"\\\n])*"'
    r"|'(?:\\.|[^'\\\n])*'"
)


_TEST_HEADER = re.compile(r'test\s*(?:@?"+|[A-Za-z_]\w*)?\s*\{')


_CLOSERS = {"}": "{", ")": "(", "]": "["}


def _zig_test_spans(code: str) -> list[tuple[int, int]]:
    """Locate well-formed top-level test blocks, including their doc comments."""
    # Same-length mask: braces and `test` inside literals or comments disappear.
    masked = _MASK.sub(
        lambda m: (" " if m[0].startswith("//") else '"') * len(m[0]), code
    )
    spans = []
    stack: list[str] = []
    start = None
    for token in re.finditer(r"[{}()\[\]]|(?<![\w@.])test\b", masked):
        if token[0] == "test":
            # Only at a declaration boundary: `pub test {}` is a compile error, and
            # removing it would leave a `pub` that modifies the next declaration.
            if (
                not stack
                and masked[: token.start()].rstrip()[-1:] in ("", ";", "}", ",")
                and _TEST_HEADER.match(masked, token.start())
            ):
                start = token.start()
        elif token[0] not in _CLOSERS:
            stack.append(token[0])
        elif not stack or stack.pop() != _CLOSERS[token[0]]:
            break  # Mismatched delimiter: nothing from here on can be trusted.
        elif not stack and start is not None:
            # Doc comments belong to the test. Left dangling, they would not compile.
            lead = re.search(
                r"(?:^[ \t]*///(?!/)[^\n]*\n)*[ \t]*\Z", code[:start], flags=re.M
            )
            spans.append((lead.start(), token.end()))
            start = None
    return spans


def strip_zig_tests(code: str, *, keep_lines: bool = True) -> str:
    """Remove top-level `test {}`, `test "name" {}` and `test decl {}` blocks.

    Tests nested in containers stay. Unclosed, mismatched and `pub test` blocks are left
    alone, so stripping never hides invalid code. Each block becomes as many newlines as
    it contained, so compiler diagnostics keep the original line numbers.
    `keep_lines=False` closes the gaps instead, as `zig fmt --check` requires.
    """
    for begin, end in reversed(_zig_test_spans(code)):
        before, after = code[:begin], code[end:]
        if keep_lines:
            code = before + "\n" * code.count("\n", begin, end) + after
            continue
        if not before or before.endswith("\n"):
            after = re.sub(r"\A[ \t]*(?:\r?\n|\Z)", "", after)
        # Join without the doubled blank line that `zig fmt --check` rejects.
        if not before.strip() or re.search(r"\n[ \t]*\r?\n\Z", before):
            after = re.sub(r"\A(?:[ \t]*\r?\n)+", "", after)
        if not after.strip() and before.strip():
            before, after = before.rstrip() + "\n", ""
        code = before + after
    return code


def check_zig_anti_cheat(code: str, config: dict[str, Any]) -> list[str]:
    if not code.strip():
        return ["empty_code"]
    source = _MASK.sub(" ", code)
    rules = config.get("anti_cheat", {})
    return [
        rule["name"]
        for group in ("directive_patterns", "forbidden_patterns")
        for rule in rules.get(group, [])
        if re.search(rule["pattern"], source)
    ]


def is_test_file(path: str) -> bool:
    name = Path(path.replace("\\", "/")).name.lower()
    return name == "eval_tests.zig" or name.startswith("test_") and name.endswith(".zig")


def _build_zig_env() -> dict[str, str]:
    home = Path.home()
    return {
        "PATH": os.pathsep.join((str(home / ".local/bin"), os.environ.get("PATH", os.defpath))),
        "ZIG_GLOBAL_CACHE_DIR": str(home / ".cache/zig"),
    }


def _run_zig(args: list[str], cwd: Path, timeout: int) -> tuple[bool, str]:
    env = _build_zig_env()
    env["TMPDIR"] = str(cwd)
    env["ZIG_GLOBAL_CACHE_DIR"] = str(cwd / ".zig-global-cache")
    env["ZIG_LOCAL_CACHE_DIR"] = str(cwd / ".zig-local-cache")
    if not shutil.which("zig", path=env["PATH"]):
        raise FileNotFoundError("zig binary not found in PATH")
    try:
        proc = subprocess.run(
            args, cwd=cwd, env=env, timeout=timeout,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, errors="replace",
        )
    except subprocess.TimeoutExpired:
        return False, f"TIMEOUT after {timeout}s running {args[0]}"
    output = proc.stdout.strip()
    return proc.returncode == 0, output


def _verify_sources(
    result: ZigVerificationResult,
    task: ZigTask,
    code: str,
    cfg: dict[str, Any],
    run_strict: bool,
    fmt_code: str,
) -> None:
    weights = cfg["rewards"]
    limits = cfg.get("execution", {})
    result.anti_cheat_violations = check_zig_anti_cheat(code, cfg)
    if result.anti_cheat_violations:
        result.anti_cheat_triggered = True
        result.reward = float(weights["anti_cheat_penalty"])
        return

    result.reward = float(weights["format_valid"])
    try:
        with tempfile.TemporaryDirectory(prefix="knurl_zig_") as tmp:
            root = Path(tmp)
            sources = {"solution.zig": code}
            for group in (sources, task.extra_files, {"eval_tests.zig": task.test_code}):
                for path, content in group.items():
                    rel = Path(path)
                    if rel.is_absolute() or ".." in rel.parts or (root / rel).exists():
                        raise ValueError(f"Unsafe or conflicting file path: {path}")
                    target = root / rel
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_text(content, encoding="utf-8")
                    if group is not sources:
                        target.chmod(0o444)

            result.compile_pass, result.check_stderr = _run_zig(
                ["zig", "test", "--test-no-exec", "eval_tests.zig"],
                root, int(limits.get("build_timeout_seconds", 90)),
            )
            if not result.compile_pass:
                return
            result.tests_pass, result.test_output = _run_zig(
                ["zig", "test", "eval_tests.zig"],
                root, int(limits.get("test_timeout_seconds", 60)),
            )
            if run_strict:
                # Blank lines left by stripped tests are not the candidate's formatting.
                if fmt_code != code:
                    (root / "solution.zig").write_text(fmt_code, encoding="utf-8")
                result.strict_clean, result.strict_stderr = _run_zig(
                    ["zig", "fmt", "--check", "solution.zig"],
                    root, int(limits.get("strict_timeout_seconds", 10)),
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


def verify_zig_candidate(
    task: ZigTask,
    raw_model_output: str,
    *,
    rewards_config: dict[str, Any] | None = None,
    run_strict: bool = True,
    is_raw_code: bool = False,
    strip_tests: bool = False,
) -> ZigVerificationResult:
    start = time.perf_counter()
    result = ZigVerificationResult(task.task_id)
    if is_raw_code:
        code = raw_model_output
        result.format_valid = bool(code.strip())
    else:
        code, result.format_valid, result.extract_error = extract_zig_candidate(
            raw_model_output
        )
    fmt_code = code or ""
    if strip_tests and result.format_valid and code:
        stripped = strip_zig_tests(code)
        # A tests-only answer fails to compile instead of looking like empty-code cheating.
        if stripped.strip():
            result.tests_stripped = stripped != code
            fmt_code = strip_zig_tests(code, keep_lines=False)
            code = stripped
    if result.format_valid and code:
        result.extracted_code = code
        _verify_sources(
            result, task, code, rewards_config or load_zig_rewards_config(), run_strict, fmt_code
        )
    result.verify_seconds = round(time.perf_counter() - start, 3)
    return result
