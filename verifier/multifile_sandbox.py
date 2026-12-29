"""Phase 2 Multi-File Rust Cargo Workspace Verifier Sandbox.

Supports multi-file Rust crates (`Cargo.toml` + multiple `src/**/*.rs` modules +
locked `tests/eval_tests.rs`), parses structured multi-file model outputs
(`<<<FILE path>>> ... <<<END>>>` or labeled fenced ```rust blocks), enforces
strict path/anti-cheat isolation, and scores via offline `cargo check`,
`cargo test`, and `cargo clippy -- -D warnings`.
"""

from __future__ import annotations

import os
import re
import shutil
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from verifier.rust_sandbox import (
    DEFAULT_REWARDS_CONFIG,
    DEFAULT_TARGET_DIR,
    _build_cargo_env,
    _run_cargo,
    check_anti_cheat,
    load_rewards_config,
    strip_thinking_blocks,
)

FILE_TAG_RE = re.compile(
    r"<<<FILE\s+([^\s>]+)\s*>>>\s*(?:```(?:rust|rs)?\s*\n)?(.*?)(?:\n```)?\s*<<<END>>>",
    re.DOTALL,
)
HEADING_FENCE_RE = re.compile(
    r"(?:^|\n)(?:#+\s*`?([a-zA-Z0-9_./-]+\.rs)`?|\*\*`?([a-zA-Z0-9_./-]+\.rs)`?\*\*)\s*\n```(?:rust|rs)?\s*\n(.*?)```",
    re.DOTALL,
)
COMMENT_FENCE_RE = re.compile(
    r"```(?:rust|rs)?\s*\n\s*//\s*(?:file:\s*)?(src/[a-zA-Z0-9_./-]+\.rs)\s*\n(.*?)```",
    re.DOTALL,
)


@dataclass
class MultiFileRustTask:
    task_id: str
    category: str
    error_code: str
    description: str
    cargo_toml: str
    broken_files: dict[str, str]
    test_code: str
    compiler_error: str = ""
    reference_files: dict[str, str] = field(default_factory=dict)
    source: str = "phase2_multifile"
    license: str = "Apache-2.0"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MultiFileRustTask:
        return cls(**data)


@dataclass
class MultiFileVerificationResult:
    task_id: str
    format_valid: bool = False
    files_modified: list[str] = field(default_factory=list)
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

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _normalize_rel_path(raw: str) -> str:
    p = raw.strip().strip("`\"'").lstrip("./")
    return p


def extract_multifile_patches(
    raw_output: str,
    allowed_files: set[str],
) -> tuple[dict[str, str] | None, str]:
    """Extract `{rel_path: new_contents}` from structured multi-file model output.

    Supports:
      1. Canonical `<<<FILE src/foo.rs>>> ... <<<END>>>` blocks
      2. Markdown heading + fenced rust block (`### src/foo.rs\n```rust ... ``` `)
      3. Fenced rust block with `// file: src/foo.rs` header comment
    """
    cleaned = strip_thinking_blocks(raw_output)
    patches: dict[str, str] = {}

    for m in FILE_TAG_RE.finditer(cleaned):
        rel = _normalize_rel_path(m.group(1))
        if rel in patches:
            return None, f"duplicate_file_entry:{rel}"
        patches[rel] = m.group(2).strip() + "\n"

    if not patches:
        for m in HEADING_FENCE_RE.finditer(cleaned):
            rel = _normalize_rel_path(m.group(1) or m.group(2))
            if rel in patches:
                return None, f"duplicate_file_entry:{rel}"
            patches[rel] = m.group(3).strip() + "\n"

    if not patches:
        for m in COMMENT_FENCE_RE.finditer(cleaned):
            rel = _normalize_rel_path(m.group(1))
            if rel in patches:
                return None, f"duplicate_file_entry:{rel}"
            patches[rel] = m.group(2).strip() + "\n"

    if not patches:
        return None, "no_multifile_blocks_found"

    # Reject path traversal or attempts to overwrite locked tests/Cargo.toml
    for rel in patches:
        if ".." in rel or rel.startswith("/"):
            return None, f"unsafe_path:{rel}"
        if rel.startswith("tests/") or rel == "Cargo.toml":
            return None, f"locked_file_modified:{rel}"
        if allowed_files and rel not in allowed_files and not rel.startswith("src/"):
            return None, f"disallowed_path:{rel}"

    return patches, ""


def _write_multifile_crate(
    crate_dir: Path,
    cargo_toml: str,
    files: dict[str, str],
    test_code: str,
    lockfile_src: Path | None = None,
) -> None:
    (crate_dir / "Cargo.toml").write_text(cargo_toml, encoding="utf-8")
    if lockfile_src is not None and lockfile_src.exists():
        shutil.copy2(lockfile_src, crate_dir / "Cargo.lock")
    for rel, content in files.items():
        dest = crate_dir / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(content, encoding="utf-8")
    tests_dir = crate_dir / "tests"
    tests_dir.mkdir(parents=True, exist_ok=True)
    eval_test_path = tests_dir / "eval_tests.rs"
    eval_test_path.write_text(test_code, encoding="utf-8")
    os.chmod(eval_test_path, 0o444)


def capture_multifile_compiler_error(
    task: MultiFileRustTask,
    target_dir: Path = DEFAULT_TARGET_DIR,
    timeout: int = 45,
) -> tuple[bool, str]:
    """Run `cargo check` on `task.broken_files`; returns `(compiled_ok, stderr)`."""
    lockfile = target_dir.parent / "Cargo.lock"
    env = _build_cargo_env(target_dir, offline=True)
    with tempfile.TemporaryDirectory(prefix="knurl_mf_err_") as tmp:
        crate_dir = Path(tmp)
        _write_multifile_crate(crate_dir, task.cargo_toml, task.broken_files, task.test_code, lockfile)
        ok, combined = _run_cargo(["check", "--tests", "--color=never"], crate_dir, env, timeout)
        return ok, combined


def verify_multifile_candidate(
    task: MultiFileRustTask,
    raw_output: str | dict[str, str],
    *,
    rewards_config: dict[str, Any] | None = None,
    target_dir: Path = DEFAULT_TARGET_DIR,
    run_clippy: bool = True,
) -> MultiFileVerificationResult:
    """Verify a multi-file Rust repair candidate inside an isolated Cargo sandbox."""
    t0 = time.perf_counter()
    cfg = rewards_config or load_rewards_config(DEFAULT_REWARDS_CONFIG)
    rw = cfg["rewards"]
    exe = cfg["execution"]

    res = MultiFileVerificationResult(task_id=task.task_id)
    allowed = set(task.broken_files.keys())

    if isinstance(raw_output, dict):
        patches = dict(raw_output)
        extract_err = ""
    else:
        patches, extract_err = extract_multifile_patches(raw_output, allowed)

    if patches is None:
        res.extract_error = extract_err
        res.reward = 0.0
        res.verify_seconds = round(time.perf_counter() - t0, 3)
        return res

    res.format_valid = True
    res.files_modified = sorted(patches.keys())

    # Anti-cheat across every modified file
    violations: list[str] = []
    for rel, code in sorted(patches.items()):
        for v in check_anti_cheat(code, cfg):
            violations.append(f"{rel}:{v}")
    if violations:
        res.anti_cheat_triggered = True
        res.anti_cheat_violations = violations
        res.reward = float(rw["anti_cheat_penalty"])
        res.verify_seconds = round(time.perf_counter() - t0, 3)
        return res

    merged_files = dict(task.broken_files)
    merged_files.update(patches)
    lockfile = target_dir.parent / "Cargo.lock"
    env = _build_cargo_env(target_dir, offline=bool(exe.get("offline", True)))

    with tempfile.TemporaryDirectory(prefix="knurl_mf_sbx_") as tmp:
        crate_dir = Path(tmp)
        _write_multifile_crate(crate_dir, task.cargo_toml, merged_files, task.test_code, lockfile)

        ok_chk, out_chk = _run_cargo(
            ["check", "--tests", "--color=never"],
            crate_dir,
            env,
            int(exe["check_timeout_seconds"]),
        )
        res.check_stderr = out_chk
        if not ok_chk:
            res.reward = float(rw["format_valid"])
            res.verify_seconds = round(time.perf_counter() - t0, 3)
            return res

        res.compile_pass = True

        ok_tst, out_tst = _run_cargo(
            ["test", "--test", "eval_tests", "--color=never"],
            crate_dir,
            env,
            int(exe["test_timeout_seconds"]),
        )
        res.test_output = out_tst
        if ok_tst:
            res.tests_pass = True

        if run_clippy:
            ok_clp, out_clp = _run_cargo(
                ["clippy", "--lib", "--color=never", "--", "-D", "warnings"],
                crate_dir,
                env,
                int(exe["clippy_timeout_seconds"]),
            )
            res.clippy_stderr = out_clp
            res.clippy_clean = ok_clp

    total_r = float(rw["format_valid"]) + float(rw["compile_pass"])
    if res.tests_pass:
        total_r += float(rw["tests_pass"])
    if res.clippy_clean:
        total_r += float(rw["clippy_clean"])
    res.reward = round(total_r, 4)
    res.verify_seconds = round(time.perf_counter() - t0, 3)
    return res
