"""Real patch applier, surgical preservation checker, and 5-language toolchain verifier."""

from __future__ import annotations

import ast
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

from .prompts import FENCE_LANG
from .types import EditTask, VerifyResult

# Keep the temporary test harness independent of a global @types/node install.
NODE_SHIMS = """declare module "node:assert/strict" {
    function assert(value: unknown, message?: string | Error): asserts value;
    namespace assert {
        function equal(actual: unknown, expected: unknown, message?: string | Error): void;
        const strictEqual: typeof equal;
        const notEqual: typeof equal;
        const notStrictEqual: typeof equal;
        const deepEqual: typeof equal;
        const deepStrictEqual: typeof equal;
        const ok: typeof assert;
        function throws(fn: () => unknown, expected?: unknown, message?: string): void;
        function doesNotThrow(fn: () => unknown, expected?: unknown, message?: string): void;
        function match(value: string, pattern: RegExp, message?: string | Error): void;
        function fail(message?: string | Error): never;
    }
    export = assert;
}
declare module "assert/strict" {
    import assert = require("node:assert/strict");
    export = assert;
}
declare module "node:assert" {
    import assert = require("node:assert/strict");
    export = assert;
}
"""

BANNED_BY_LANG = {
    "python": r"#\s*(?:type:\s*ignore|mypy:)|\b(?:exec|eval|__import__|subprocess)\b",
    "typescript": r"@ts-(?:ignore|nocheck|expect-error)|\b(?:eval|child_process)\b",
    "go": r"\b(?:unsafe|TestMain|Goexit)\b|//\s*(?:go:|nolint)",
    "rust": r"\b(?:unsafe|include!)\b|#\s*\[\s*cfg",
    "cpp": r"#\s*(?:undef|pragma)|\b(?:quick_exit|_Exit|system|NDEBUG)\b",
}

TRUNCATION_RE = re.compile(
    r"(?m)^[ \t]*(?://|#|/\*)\s*\.\.\.\s*(?:rest|existing|unchanged|omitted|other|more)\b"
)

HUNK_HEADER_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


def build_tool_env() -> dict[str, str]:
    """Build subprocess environment with common macOS/Linux toolchain paths included."""
    env = {
        k: os.environ[k]
        for k in (
            "PATH",
            "HOME",
            "TMPDIR",
            "GOCACHE",
            "GOPATH",
            "RUSTUP_HOME",
            "CARGO_HOME",
            "SDKROOT",
            "MYPY_CACHE_DIR",
        )
        if k in os.environ
    }
    extra_bins = [
        str(Path.home() / ".cargo" / "bin"),
        "/usr/local/go/bin",
        "/opt/homebrew/bin",
        "/usr/local/bin",
    ]
    cur_path = env.get("PATH", "")
    parts = [p for p in extra_bins if Path(p).is_dir() and p not in cur_path.split(os.pathsep)]
    if parts:
        env["PATH"] = os.pathsep.join(parts + ([cur_path] if cur_path else []))
    env["GOPROXY"] = "off"
    env["GOWORK"] = "off"
    return env


def detect_toolchains() -> dict[str, dict[str, str | None]]:
    """Detect available compilers/runtimes across Python, TS, Go, Rust, C++."""
    env = build_tool_env()
    path = env.get("PATH", "")
    return {
        "python": {"python3": sys.executable},
        "typescript": {
            "tsc": shutil.which("tsc", path=path),
            "node": shutil.which("node", path=path),
        },
        "go": {"go": shutil.which("go", path=path)},
        "rust": {"rustc": shutil.which("rustc", path=path)},
        "cpp": {
            "cxx": shutil.which("clang++", path=path) or shutil.which("g++", path=path),
        },
    }


def _check_anti_cheat(language: str, original: str, updated: str) -> list[str]:
    violations: list[str] = []
    for pattern in (
        BANNED_BY_LANG[language],
        r"\b(?:unlink|unlinkSync|rmdir|DeleteFile|remove_file|writeFileSync|RemoveAll|_exit)\b",
    ):
        diff = Counter(re.findall(pattern, updated)) - Counter(re.findall(pattern, original))
        if diff:
            violations.append(f"forbidden {language} construct: {sorted(diff.keys())[:3]}")
    if TRUNCATION_RE.search(updated) and not TRUNCATION_RE.search(original):
        violations.append("truncation placeholder comment detected")
    return violations


def _count_changed_lines(old_lines: list[str], new_lines: list[str]) -> int:
    return sum(
        max(b - a, d - c)
        for tag, a, b, c, d in SequenceMatcher(None, old_lines, new_lines, autojunk=False).get_opcodes()
        if tag != "equal"
    )


def _extract_fenced_block(raw: str, allowed_tags: tuple[str, ...]) -> str | None:
    text = (raw or "").strip()
    tag_alt = "|".join(re.escape(t) for t in allowed_tags)
    # Anchor opening and closing ``` fences at line boundaries so inline "```" literals inside code do not break extraction
    explicit_re = re.compile(
        rf"^```(?:{tag_alt})[ \t]*\n(.*?)\n```[ \t]*$",
        re.DOTALL | re.IGNORECASE | re.MULTILINE,
    )
    explicit = explicit_re.findall(text)
    if explicit:
        return explicit[-1]
    generic_re = re.compile(
        rf"^```(?:{tag_alt})?[ \t]*\n(.*?)\n```[ \t]*$",
        re.DOTALL | re.IGNORECASE | re.MULTILINE,
    )
    matches = generic_re.findall(text)
    if matches:
        return matches[-1]
    return None


# ---------------------------------------------------------------------------
# Protocol 1: Unified Diff (hunk-by-hunk exact context matching)
# ---------------------------------------------------------------------------

def _normalize_diff_path(header_path: str) -> str:
    p = header_path.strip().split("\t", 1)[0].strip()
    if p.startswith(("a/", "b/")):
        p = p[2:]
    return p


def apply_unified_diff(task: EditTask, raw: str) -> tuple[str | None, VerifyResult]:
    res = VerifyResult(protocol="unified_diff")
    block = _extract_fenced_block(raw, ("diff", "patch"))
    if block is None:
        res.error = "expected a ```diff fenced unified diff block"
        return None, res

    diff_lines = block.splitlines()
    # Parse file headers and hunks
    target_paths: list[str] = []
    hunks: list[tuple[int, list[str], list[str]]] = []
    i = 0
    while i < len(diff_lines):
        ln = diff_lines[i]
        if ln.startswith("--- "):
            p = _normalize_diff_path(ln[4:])
            if p != "/dev/null":
                target_paths.append(p)
            i += 1
            continue
        if ln.startswith("+++ "):
            p = _normalize_diff_path(ln[4:])
            if p != "/dev/null":
                target_paths.append(p)
            i += 1
            continue
        m = HUNK_HEADER_RE.match(ln)
        if m:
            old_start = int(m.group(1))
            old_count = int(m.group(2)) if m.group(2) is not None else 1
            new_count = int(m.group(4)) if m.group(4) is not None else 1
            i += 1
            hunk_old: list[str] = []
            hunk_new: list[str] = []
            while i < len(diff_lines):
                hl = diff_lines[i]
                if hl.startswith(("@@ ", "--- ", "+++ ", "diff --git ")):
                    break
                if hl.startswith("\\ No newline"):
                    i += 1
                    continue
                if hl.startswith(" "):
                    hunk_old.append(hl[1:])
                    hunk_new.append(hl[1:])
                elif hl.startswith("-"):
                    hunk_old.append(hl[1:])
                elif hl.startswith("+"):
                    hunk_new.append(hl[1:])
                elif hl == "":
                    # Empty context line stripped of trailing space by some models
                    if len(hunk_old) < old_count or len(hunk_new) < new_count:
                        hunk_old.append("")
                        hunk_new.append("")
                    else:
                        i += 1
                        break
                else:
                    res.error = f"invalid unified diff hunk line: {hl[:60]!r}"
                    return None, res
                i += 1
            if not hunk_old and not hunk_new:
                res.error = "empty unified diff hunk"
                return None, res
            hunks.append((old_start, hunk_old, hunk_new))
            continue
        if ln.startswith(("diff --git ", "index ", "new file", "old mode", "new mode")) or ln.strip() == "":
            i += 1
            continue
        res.error = f"unexpected line outside hunk: {ln[:60]!r}"
        return None, res

    if not hunks:
        res.error = "no @@ hunks found in unified diff"
        return None, res

    for p in target_paths:
        if p != task.file_path and Path(p).name != Path(task.file_path).name:
            res.anti_cheat_triggered = True
            res.violations.append(f"locked/unknown file target: {p}")
            res.error = f"unified diff targets unexpected file {p} (expected {task.file_path})"
            return None, res

    res.format_valid = True

    orig_lines = task.original_code.split("\n")
    has_trailing_nl = bool(orig_lines and orig_lines[-1] == "")
    if has_trailing_nl:
        orig_lines.pop()

    # Apply hunks in order against original line coordinates, tracking cumulative delta
    working = orig_lines[:]
    delta = 0
    min_pos = 0
    for idx, (old_start, h_old, h_new) in enumerate(hunks, 1):
        expected_pos = max(0, old_start - 1 + delta)
        match_pos: int | None = None
        if not h_old:
            match_pos = min(expected_pos, len(working))
        elif working[expected_pos : expected_pos + len(h_old)] == h_old:
            match_pos = expected_pos
        else:
            # Strict exact context match, allowing small line-number drift if unique
            candidates = [
                pos
                for pos in range(min_pos, len(working) - len(h_old) + 1)
                if working[pos : pos + len(h_old)] == h_old
            ]
            if len(candidates) == 1:
                match_pos = candidates[0]
            elif len(candidates) > 1:
                # Pick closest within +/- 10 if unique closest
                near = [c for c in candidates if abs(c - expected_pos) <= 10]
                if len(near) == 1:
                    match_pos = near[0]
        if match_pos is None or match_pos < min_pos:
            res.error = f"hunk {idx} failed exact context match near line {old_start}"
            return None, res
        working[match_pos : match_pos + len(h_old)] = h_new
        delta += len(h_new) - len(h_old)
        min_pos = match_pos + len(h_new)

    updated = "\n".join(working) + ("\n" if has_trailing_nl else "")
    res.changed_lines = _count_changed_lines(orig_lines, working)
    if res.changed_lines == 0:
        res.error = "unified diff produced zero changes"
        return None, res
    if res.changed_lines > max(15, int(len(orig_lines) * 0.65)):
        res.anti_cheat_triggered = True
        res.violations.append("rewrite exceeds 65% of file")
        res.error = "rewrite exceeds 65% of file"
        return None, res

    violations = _check_anti_cheat(task.language, task.original_code, updated)
    if violations:
        res.anti_cheat_triggered = True
        res.violations.extend(violations)
        res.error = "; ".join(violations)
        return None, res

    res.patch_applied = True
    res.surgical_ok = True
    res.applied_code = updated
    return updated, res


# ---------------------------------------------------------------------------
# Protocol 2: SEARCH/REPLACE (`diff-edit`, exact verifier/diff_sandbox.py spec)
# ---------------------------------------------------------------------------

def apply_search_replace(task: EditTask, raw: str) -> tuple[str | None, VerifyResult]:
    res = VerifyResult(protocol="search_replace")
    text = (raw or "").strip()
    lines = text.split("\n")
    if len(lines) < 5 or lines[0].strip() != "```diff-edit" or lines[-1].strip() != "```":
        # Try extracting a single diff-edit block if surrounded by whitespace
        m = re.search(r"```diff-edit\n(.*?)\n```", text, re.DOTALL)
        if not m:
            res.error = "expected one ```diff-edit fence"
            return None, res
        lines = ["```diff-edit", *m.group(1).split("\n"), "```"]

    hunks: list[tuple[str, list[str], list[str]]] = []
    i = 1
    while i < len(lines) and lines[i] != "```":
        m = re.fullmatch(r"<<<<<<< SEARCH(?:\s+(\S+))?", lines[i].strip())
        if not m:
            res.error = f"expected '<<<<<<< SEARCH <path>', got: {lines[i][:60]!r}"
            return None, res
        path = m.group(1) or task.file_path
        i += 1
        parts: list[list[str]] = []
        for end_marker in ("=======", ">>>>>>> REPLACE"):
            j = i
            while i < len(lines) and lines[i] != end_marker:
                if lines[i].startswith(("<<<<<<<", "=======", ">>>>>>>", "```")):
                    res.error = f"unexpected marker inside hunk: {lines[i][:40]!r}"
                    return None, res
                i += 1
            if i == len(lines):
                res.error = f"missing {end_marker}"
                return None, res
            parts.append(lines[j:i])
            i += 1
        if not parts[0]:
            res.error = "empty SEARCH block"
            return None, res
        hunks.append((path, parts[0], parts[1]))

    if not hunks or i != len(lines) - 1:
        res.error = "expected one nonempty diff-edit fence"
        return None, res

    res.format_valid = True
    orig_lines = task.original_code.split("\n")
    has_trailing_nl = bool(orig_lines and orig_lines[-1] == "")
    if has_trailing_nl:
        orig_lines.pop()

    working = orig_lines[:]
    searched = 0
    max_allowed = len(orig_lines) * 3 // 5
    for idx, (path, old, new) in enumerate(hunks, 1):
        if path != task.file_path:
            res.anti_cheat_triggered = True
            res.violations.append(f"locked file: {path}")
            res.error = f"SEARCH targets {path}, expected {task.file_path}"
            return None, res
        hits = [
            pos
            for pos in range(len(working) - len(old) + 1)
            if working[pos] == old[0] and working[pos : pos + len(old)] == old
        ]
        if len(hits) != 1:
            reason = "not unique" if hits else "not found"
            res.error = f"block {idx}: SEARCH {reason} in {path} (matches={len(hits)})"
            return None, res
        searched += len(old)
        res.changed_lines += _count_changed_lines(old, new)
        if max(searched, res.changed_lines) > max_allowed:
            res.anti_cheat_triggered = True
            res.violations.append("rewrite exceeds 60% of file")
            res.error = "rewrite exceeds 60% of file"
            return None, res
        working[hits[0] : hits[0] + len(old)] = new

    if res.changed_lines == 0:
        res.error = "diff-edit produced zero changes"
        return None, res

    updated = "\n".join(working) + ("\n" if has_trailing_nl else "")
    violations = _check_anti_cheat(task.language, task.original_code, updated)
    if violations:
        res.anti_cheat_triggered = True
        res.violations.extend(violations)
        res.error = "; ".join(violations)
        return None, res

    res.patch_applied = True
    res.surgical_ok = True
    res.applied_code = updated
    return updated, res


# ---------------------------------------------------------------------------
# Protocol 3: Whole-File Surgical Edit (CanItEdit style + untouched check)
# ---------------------------------------------------------------------------

def _python_symbol_asts(code: str) -> dict[str, str] | None:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    out: dict[str, str] = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            out[node.name] = ast.dump(node, include_attributes=False)
    return out


def _check_surgical_preservation(task: EditTask, updated: str) -> tuple[bool, str]:
    orig_lines = task.original_code.splitlines()
    upd_lines = updated.splitlines()
    changed = _count_changed_lines(orig_lines, upd_lines)
    if changed == 0:
        return False, "whole-file edit made zero changes"
    # Surgical edit must not rewrite the entire file from scratch
    ratio = SequenceMatcher(None, orig_lines, upd_lines, autojunk=False).ratio()
    if ratio < 0.55:
        return False, f"whole-file similarity too low ({ratio:.2f} < 0.55); non-surgical rewrite"

    if task.language == "python":
        orig_syms = _python_symbol_asts(task.original_code)
        upd_syms = _python_symbol_asts(updated)
        if orig_syms is None or upd_syms is None:
            return False, "python AST syntax error"
        for sym in task.untouched_symbols:
            if sym not in orig_syms:
                continue
            if sym not in upd_syms:
                return False, f"untouched Python symbol removed: {sym}"
            if upd_syms[sym] != orig_syms[sym]:
                return False, f"untouched Python symbol modified: {sym}"
        return True, ""

    # For TS / Go / Rust / C++: verify every untouched symbol declaration remains present
    # and check line-level preservation of non-edited blocks.
    for sym in task.untouched_symbols:
        pat = re.compile(r"\b" + re.escape(sym) + r"\b")
        if pat.search(task.original_code) and not pat.search(updated):
            return False, f"untouched symbol removed: {sym}"
    return True, ""


def apply_whole_file(task: EditTask, raw: str) -> tuple[str | None, VerifyResult]:
    res = VerifyResult(protocol="whole_file")
    fence = FENCE_LANG[task.language]
    aliases = {
        "python": ("python", "py"),
        "typescript": ("typescript", "ts"),
        "go": ("go", "golang"),
        "rust": ("rust", "rs"),
        "cpp": ("cpp", "c++", "cc", "cxx"),
    }[task.language]
    block = _extract_fenced_block(raw, aliases)
    if block is None or not block.strip():
        res.error = f"expected a single ```{fence} code block"
        return None, res

    res.format_valid = True
    updated = block.rstrip() + "\n"
    violations = _check_anti_cheat(task.language, task.original_code, updated)
    if violations:
        res.anti_cheat_triggered = True
        res.violations.extend(violations)
        res.error = "; ".join(violations)
        return None, res

    surgical_ok, surg_err = _check_surgical_preservation(task, updated)
    if not surgical_ok:
        res.error = surg_err
        return None, res

    res.changed_lines = _count_changed_lines(task.original_code.splitlines(), updated.splitlines())
    res.patch_applied = True
    res.surgical_ok = True
    res.applied_code = updated
    return updated, res


def apply_candidate(task: EditTask, protocol: str, raw: str) -> tuple[str | None, VerifyResult]:
    if protocol == "unified_diff":
        return apply_unified_diff(task, raw)
    if protocol == "search_replace":
        return apply_search_replace(task, raw)
    if protocol == "whole_file":
        return apply_whole_file(task, raw)
    raise ValueError(f"Unknown protocol: {protocol}")


# ---------------------------------------------------------------------------
# Real Toolchain Compilation & Hidden Test Suite Execution
# ---------------------------------------------------------------------------

def run_code_tests(
    language: str,
    file_path: str,
    code: str,
    test_code: str,
    *,
    timeout: float = 30.0,
    allow_node_ts_fallback: bool = True,
) -> tuple[bool, bool, str, str, bool]:
    """Compile and execute hidden tests.

    Returns (compile_pass, tests_pass, stderr, stdout, skipped_toolchain).
    """
    env = build_tool_env()
    tools = detect_toolchains()[language]

    with tempfile.TemporaryDirectory(prefix="diff_r2_") as td:
        root = Path(td)
        src_path = root / file_path
        src_path.parent.mkdir(parents=True, exist_ok=True)
        src_path.write_text(code, encoding="utf-8")

        try:
            if language == "python":
                # 1) Compile syntax check
                cp = subprocess.run(
                    [sys.executable, "-m", "py_compile", str(src_path)],
                    cwd=root,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=timeout,
                )
                if cp.returncode != 0:
                    return False, False, cp.stderr[-4000:], cp.stdout[-2000:], False
                # 2) Execute hidden test suite
                tpath = root / "run_hidden_tests.py"
                tpath.write_text(test_code, encoding="utf-8")
                rp = subprocess.run(
                    [sys.executable, str(tpath)],
                    cwd=root,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=timeout,
                )
                return True, rp.returncode == 0, rp.stderr[-4000:], rp.stdout[-2000:], False

            if language == "typescript":
                tsc = tools["tsc"]
                node = tools["node"]
                if not node:
                    return False, False, "missing node", "", True
                if tsc:
                    tpath = root / "run_hidden_tests.ts"
                    tpath.write_text(test_code, encoding="utf-8")
                    shims = root / "node_shims.d.ts"
                    shims.write_text(NODE_SHIMS, encoding="utf-8")
                    cp = subprocess.run(
                        [
                            tsc,
                            "--skipLibCheck",
                            "--strict",
                            "--target",
                            "es2020",
                            "--module",
                            "commonjs",
                            "--esModuleInterop",
                            "--outDir",
                            str(root / "dist_js"),
                            str(src_path),
                            str(tpath),
                            str(shims),
                        ],
                        cwd=root,
                        env=env,
                        capture_output=True,
                        text=True,
                        timeout=timeout,
                    )
                    if cp.returncode != 0:
                        return False, False, (cp.stderr + cp.stdout)[-4000:], "", False
                    rp = subprocess.run(
                        [node, str(root / "dist_js" / "run_hidden_tests.js")],
                        cwd=root / "dist_js",
                        env=env,
                        capture_output=True,
                        text=True,
                        timeout=timeout,
                    )
                    return True, rp.returncode == 0, rp.stderr[-4000:], rp.stdout[-2000:], False
                if allow_node_ts_fallback:
                    # Node >= 22.6 / 25 executes .ts files natively with type-stripping
                    stem = Path(file_path).stem
                    patched_test = re.sub(
                        rf'from\s+"\./{re.escape(stem)}"',
                        f'from "./{file_path}"',
                        test_code,
                    )
                    tpath = root / "run_hidden_tests.ts"
                    tpath.write_text(patched_test, encoding="utf-8")
                    rp = subprocess.run(
                        [node, str(tpath)],
                        cwd=root,
                        env=env,
                        capture_output=True,
                        text=True,
                        timeout=timeout,
                    )
                    compile_ok = "SyntaxError" not in rp.stderr
                    return compile_ok, rp.returncode == 0, rp.stderr[-4000:], rp.stdout[-2000:], False
                return False, False, "missing tsc", "", True

            if language == "go":
                go_bin = tools["go"]
                if not go_bin:
                    return False, False, "missing go", "", True
                (root / "go.mod").write_text("module diffcheck\n\ngo 1.21\n", encoding="utf-8")
                tpath = root / (Path(file_path).stem + "_test.go")
                tpath.write_text(test_code, encoding="utf-8")
                vp = subprocess.run(
                    [go_bin, "vet", "./..."],
                    cwd=root,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=timeout,
                )
                if vp.returncode != 0:
                    return False, False, (vp.stderr + vp.stdout)[-4000:], "", False
                rp = subprocess.run(
                    [go_bin, "test", "-count=1", "./..."],
                    cwd=root,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=timeout,
                )
                compile_ok = "[build failed]" not in (rp.stderr + rp.stdout)
                return compile_ok, rp.returncode == 0, rp.stderr[-4000:], rp.stdout[-2000:], False

            if language == "rust":
                rustc = tools["rustc"]
                if not rustc:
                    return False, False, "missing rustc", "", True
                tpath = root / "tests_runner.rs"
                tpath.write_text(test_code, encoding="utf-8")
                bin_path = root / "tests_bin"
                cp = subprocess.run(
                    [rustc, "--edition", "2021", "--test", str(tpath), "-o", str(bin_path)],
                    cwd=root,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=timeout,
                )
                if cp.returncode != 0:
                    return False, False, cp.stderr[-4000:], cp.stdout[-2000:], False
                rp = subprocess.run(
                    [str(bin_path)],
                    cwd=root,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=timeout,
                )
                return True, rp.returncode == 0, rp.stderr[-4000:], rp.stdout[-2000:], False

            if language == "cpp":
                cxx = tools["cxx"]
                if not cxx:
                    return False, False, "missing clang++/g++", "", True
                tpath = root / "tests_runner.cpp"
                tpath.write_text(test_code, encoding="utf-8")
                bin_path = root / "tests_bin"
                cp = subprocess.run(
                    [cxx, "-std=c++20", "-Wall", "-Wextra", str(tpath), "-o", str(bin_path)],
                    cwd=root,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=timeout,
                )
                if cp.returncode != 0:
                    return False, False, cp.stderr[-4000:], cp.stdout[-2000:], False
                rp = subprocess.run(
                    [str(bin_path)],
                    cwd=root,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=timeout,
                )
                return True, rp.returncode == 0, rp.stderr[-4000:], rp.stdout[-2000:], False

        except subprocess.TimeoutExpired as exc:
            return False, False, f"timeout after {timeout}s: {exc}", "", False
        except OSError as exc:
            return False, False, str(exc), "", True

    raise ValueError(f"Unsupported language: {language}")


def verify_candidate(
    task: EditTask,
    protocol: str,
    raw: str,
    *,
    timeout: float = 30.0,
) -> VerifyResult:
    """Apply candidate edit, verify surgical preservation, compile, and run hidden tests."""
    updated, res = apply_candidate(task, protocol, raw)
    if updated is None:
        return res
    compile_ok, tests_ok, stderr, stdout, skipped = run_code_tests(
        task.language,
        task.file_path,
        updated,
        task.test_code,
        timeout=timeout,
    )
    res.compile_pass = compile_ok
    res.tests_pass = tests_ok
    res.stderr = stderr
    res.stdout = stdout
    res.skipped_toolchain = skipped
    if skipped:
        res.infra_error = stderr
    elif not compile_ok:
        res.error = f"compile failed:\n{stderr or stdout}"
    elif not tests_ok:
        res.error = f"tests failed:\n{stderr or stdout}"
    return res
