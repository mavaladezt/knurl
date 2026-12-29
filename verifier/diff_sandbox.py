"""Exact edit verifier. Execute untrusted submissions only on isolated workers."""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
from collections import Counter
from dataclasses import dataclass, field, fields
from difflib import SequenceMatcher
from pathlib import Path

EXT = {"python": "py", "typescript": "ts", "go": "go", "rust": "rs", "cpp": "cpp"}
TEST = {
    "python": "test_solution.py",
    "typescript": "solution.test.js",
    "go": "solution_test.go",
    "rust": "tests.rs",
    "cpp": "tests.cpp",
}


@dataclass
class DiffTask:
    task_id: str
    family_id: str
    language: str
    description: str
    file_path: str
    original_code: str
    test_code: str
    extra_files: dict[str, str] = field(default_factory=dict)
    compiler_error: str = ""
    reference_patch: str = ""
    category: str = "bug"
    source: str = "knurl_diff_cleanroom"
    license: str = "MIT"

    def __post_init__(self):
        if self.language not in EXT:
            raise ValueError("unsupported language")
        for name in [self.file_path, *self.extra_files]:
            if not re.fullmatch(r"[\w][\w./-]*", name) or any(
                part in ("", ".", "..") for part in name.split("/")
            ):
                raise ValueError("invalid file path")
        if (
            self.file_path in self.extra_files
            or {self.file_path, *self.extra_files} & {TEST[self.language]}
            or re.search(
                r"(?i)(^|/)(tests?/|test[_.]|tests?\.)|[._]tests?\.", self.file_path
            )
        ):
            raise ValueError("locked test or duplicate file")

    @classmethod
    def from_dict(cls, row):
        return cls(**{f.name: row[f.name] for f in fields(cls) if f.name in row})


@dataclass
class DiffVerifyResult:
    format_valid: bool = False
    patch_applied: bool = False
    patch_error: str = ""
    compile_pass: bool = False
    tests_pass: bool = False
    anti_cheat_triggered: bool = False
    anti_cheat_violations: list[str] = field(default_factory=list)
    changed_lines: int = 0
    max_allowed_changed_lines: int = 0
    patch_chars: int = 0
    original_chars: int = 0
    compression_ratio: float = 0
    reward: float = 0
    stderr: str = ""
    stdout: str = ""
    infra_error: str = ""


def parse_patch(raw, *, tolerant_header: bool = False, default_path: str | None = None):
    lines = raw.strip().split("\n")
    hunks = []
    if lines[0] != "```diff-edit" or lines[-1] != "```":
        raise ValueError("expected one diff-edit fence")
    i = 1
    while i < len(lines) and lines[i] != "```":
        if tolerant_header and default_path and lines[i] == "<<<<<<< SEARCH":
            path = default_path
        else:
            m = re.fullmatch(r"<<<<<<< SEARCH (\S+)", lines[i])
            if not m:
                raise ValueError("expected SEARCH path")
            path = m[1]
        i += 1
        parts = []
        for end in ("=======", ">>>>>>> REPLACE"):
            j = i
            while i < len(lines) and lines[i] != end:
                if lines[i].startswith(("<<<<<<<", "=======", ">>>>>>>", "```")):
                    raise ValueError("unexpected marker")
                i += 1
            if i == len(lines):
                raise ValueError("missing " + end)
            parts.append(lines[j:i])
            i += 1
        if not parts[0]:
            raise ValueError("empty SEARCH")
        hunks.append((path, *parts))
    if not hunks or i != len(lines) - 1:
        raise ValueError("expected one nonempty diff-edit fence")
    return hunks


BANNED = {
    "python": r"#\s*(?:type:\s*ignore|mypy:)|\b(?:Any|cast|exec|eval|exit|quit|pytest|unittest|__import__|subprocess|open)\b",
    "typescript": r"@ts-(?:ignore|nocheck|expect-error)|\b(?:any|eval|process|require)\b",
    "go": r"\b(?:unsafe|TestMain|Exit|Goexit)\b|//\s*(?:go:|nolint)",
    "rust": r"\b(?:unsafe|allow|expect!|exit|include!|ignore)\b|#\s*\[\s*cfg",
    "cpp": r"#\s*(?:define|undef|pragma)|\b(?:exit|quick_exit|_Exit|system|no_sanitize\w*|NDEBUG)\b",
}


def apply_patch(task, raw, *, whole_file=False, tolerant_header: bool = False):
    """Return (new source or None, diagnostics). Apply in response order, atomically."""
    src = task.original_code
    lines = src.split("\n")
    newline = lines[-1] == ""
    if newline:
        lines.pop()
    r = DiffVerifyResult(
        original_chars=len(src),
        patch_chars=len(raw),
        compression_ratio=len(src) / max(len(raw), 1),
        max_allowed_changed_lines=len(lines) * 3 // 5,
    )
    try:
        if whole_file:
            m = re.fullmatch(
                r"```" + task.language + r"\n((?:(?!^```).)+?)\n```",
                raw.strip(),
                re.DOTALL | re.MULTILINE,
            )
            if not m:
                raise ValueError("expected one complete " + task.language + " fence")
            hunks = [(task.file_path, lines[:], m[1].split("\n"))]
        else:
            hunks = parse_patch(raw, tolerant_header=tolerant_header, default_path=task.file_path)
    except ValueError as e:
        r.patch_error = str(e)
        return None, r
    r.format_valid = True
    searched = 0
    for n, (path, old, new) in enumerate(hunks, 1):
        if path != task.file_path:
            r.anti_cheat_violations.append("locked file: " + path)
            break
        hits = [
            i
            for i, line in enumerate(lines)
            if line == old[0] and lines[i : i + len(old)] == old
        ]
        if len(hits) != 1:
            reason = "not unique" if hits else "not found"
            r.patch_error = (
                f"block {n}: SEARCH {reason} in {path} (matches={len(hits)})"
            )
            return None, r
        searched += len(old)
        r.changed_lines += sum(
            max(b - a, d - c)
            for tag, a, b, c, d in SequenceMatcher(
                None, old, new, autojunk=False
            ).get_opcodes()
            if tag != "equal"
        )
        if (
            not whole_file
            and max(searched, r.changed_lines) > r.max_allowed_changed_lines
        ):
            r.anti_cheat_violations.append("rewrite exceeds 60% of file")
            break
        lines[hits[0] : hits[0] + len(old)] = new
    code = "\n".join(lines) + ("\n" if newline and lines else "")
    for pattern in (
        BANNED[task.language],
        r"\b(?:unlink|unlinkSync|remove|Remove|rmdir|DeleteFile|remove_file|writeFileSync|RemoveAll|_exit)\b",
    ):
        if Counter(re.findall(pattern, code)) - Counter(re.findall(pattern, src)):
            r.anti_cheat_violations.append("forbidden " + task.language + " construct")
    if r.anti_cheat_violations:
        r.anti_cheat_triggered = True
        r.patch_error = ", ".join(r.anti_cheat_violations)
        return None, r
    r.patch_applied = True
    return code, r


def verify_diff_candidate(task, raw, *, whole_file=False, timeout=60, tolerant_header: bool = False):
    code, r = apply_patch(task, raw, whole_file=whole_file, tolerant_header=tolerant_header)
    if code is None:
        return r
    lang = task.language
    file = task.file_path
    test = TEST[lang]
    # Rust and C++ tests include the implementation from their own translation unit.
    commands = {
        "python": (
            [[sys.executable, "-m", "mypy", "--strict", file]],
            [sys.executable, "-m", "pytest", "-q", test],
        ),
        "typescript": (
            [["tsc", "--strict", "--target", "es2020", "--module", "commonjs", file]],
            ["node", "--test", test],
        ),
        "go": (
            [["go", "vet", "./..."], ["go", "test", "-race", "-run", "^$", "./..."]],
            ["go", "test", "-race", "-count=1", "./..."],
        ),
        "rust": (
            [["rustc", "--edition", "2021", "--test", test, "-o", "check"]],
            ["./check"],
        ),
        "cpp": (
            [
                [
                    "g++",
                    "-std=c++20",
                    "-Wall",
                    "-Wextra",
                    "-fsanitize=address,undefined",
                    "-fno-sanitize-recover=all",
                    test,
                    "-o",
                    "check",
                ]
            ],
            ["./check"],
        ),
    }
    builds, run = commands[lang]
    env = {
        k: os.environ[k]
        for k in (
            "PATH",
            "HOME",
            "TMPDIR",
            "GOCACHE",
            "RUSTUP_HOME",
            "SDKROOT",
            "MYPY_CACHE_DIR",
        )
        if k in os.environ
    }
    env.update(GOPROXY="off", GOWORK="off", PYTEST_DISABLE_PLUGIN_AUTOLOAD="1")
    try:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            if lang == "go":
                (root / "go.mod").write_text("module knurl\n\ngo 1.20\n")
            for name, body in {
                file: code,
                **task.extra_files,
                test: task.test_code,
            }.items():
                p = root / name
                p.parent.mkdir(exist_ok=True, parents=True)
                p.write_text(body)
                p.chmod(0o444)
            for cmd in [*builds, run]:
                if cmd is run:
                    r.compile_pass = True
                proc = subprocess.run(
                    cmd,
                    cwd=root,
                    check=False,
                    env=env,
                    capture_output=True,
                    timeout=timeout,
                    text=True,
                    errors="replace",
                )
                r.stderr += proc.stderr[-6000:]
                r.stdout += proc.stdout[-6000:]
                if any(
                    x in proc.stderr
                    for x in (
                        "No module named mypy",
                        "No module named pytest",
                        "requires cgo",
                        "license agreements",
                    )
                ):
                    r.infra_error = proc.stderr
                if any(
                    not (root / name).is_file()
                    or (root / name).is_symlink()
                    or (root / name).read_bytes() != body.encode()
                    for name, body in {test: task.test_code, **task.extra_files}.items()
                ):
                    r.anti_cheat_triggered = True
                    r.anti_cheat_violations.append("modified tests")
                    return r
                if proc.returncode or r.infra_error:
                    return r
            r.tests_pass = True
            r.reward = 1.0
    except subprocess.TimeoutExpired as e:
        r.stderr += str(e)
        if not r.compile_pass:
            r.infra_error = str(e)
    except OSError as e:
        r.infra_error = str(e)
    return r


def initial_messages(t, whole_file=False):
    rule = (
        "Return only the entire fixed file in one ```" + t.language + " fence."
        if whole_file
        else "Return only one diff-edit fence containing one or more edits. SEARCH must match unique complete lines exactly. Keep total searches and changes within 60% of the file.\n```diff-edit\n<<<<<<< SEARCH "
        + t.file_path
        + "\nold lines\n=======\nnew lines\n>>>>>>> REPLACE\n```"
    )
    return [
        {
            "role": "system",
            "content": "Fix the requested code. Preserve public APIs and tests. No suppressions or unsafe shortcuts. "
            + rule,
        },
        {
            "role": "user",
            "content": f"{t.description}\n{t.compiler_error}\n{t.file_path}\n```{t.language}\n{t.original_code}```",
        },
    ]


def feedback(r):
    return {
        "role": "user",
        "content": "Retry against the original file.\n"
        + (r.patch_error or (r.stderr + r.stdout)[-3000:]),
    }
